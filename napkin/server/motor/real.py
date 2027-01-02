"""Adaptador do motor real do mk395: o servidor HTTP conversa com o residente dos pesos já vivo.

Responsabilidades:
- Anexar-se, pelo caminho cooperativo, a um residente já carregado com `manter_vivo=1`: lê o registro
  `compartilhado.json` da carga, autentica o servidor do canal de controle por PID e instante de criação, confere com
  `estado` que ele está persistente e limpo e nunca envia `encerrar`, nunca cria nem força o processo.
- Pedir uma troca (`motor`) com a biblioteca do motor e o argv do perfil de vagas, conectar os dois canais da troca e
  falar o protocolo LOTE-MUX v1 (`protocolo_lote.py`) pelo condutor multiplexado (`condutor_lote.py`).
- Tokenizar com o tokenizador real do checkpoint e o chat template dele (reuso de `napkin.server.serve_395`), destokenizar
  em fluxo sem partir UTF-8 e aplicar as sequências de parada do pedido.
- Passar as ferramentas do pedido ao template (`tools`), re-renderizar o histórico com `tool_calls` e mensagens
  `tool`, acrescentar ao prompt o prefixo da chamada forçada e interpretar as chamadas do texto gerado pelo
  envoltório comum (`llm_http_server.tools.parse_events`), com interpretador e diagnóstico próprios de cada requisição.
- Ler as métricas que o motor escreve no stderr da troca (aceitação do MTP e faltas do Engram) e medir no relógio do
  servidor TTFT, prefill, decode e duração.
- Nos modelos com Engram e com o NumPy instalado (E16), pedir ao sistema as páginas Engram dos próximos pedaços do prompt
  (`preaquecimento_engram.py`), só do sufixo efetivo e sem alterar argv, protocolo nem reaproveitamento do KV, por
  vaga (desde antes da abertura da troca quando a requisição a abre).
- Proteger a carga compartilhada pelo protocolo sempre concluído (prompt inteiro e `fim <s>`), inclusive quando o
  cliente HTTP desiste no meio, porque um motor que sai fora do contrato contamina o residente. Os pesos que o motor
  usa são os bancos que o residente carregou da pasta dele; o `pesos=` do argv da troca só monta o plano do motor e é a
  fonte única da pasta que o servidor lê (tokenizador, modelo ativo, pré-aquecimento do Engram). Esse `pesos=` tem de
  ser a pasta carregada pelo residente: nada compara as duas, e um plano que pede banco maior que o do residente falha
  na biblioteca do motor (`adotar_bancos_residentes`).
- Recusar como pedido inválido (`InvalidRequest`, 400 nos tradutores), antes do `start` e de abrir a troca, o
  pedido cujo prompt mais `min(max_tokens, MAX_OUTPUT)` passe do contexto da vaga (com clamp monotônico de
  `max_tokens` em `MAX_OUTPUT` por `output_budget` do contrato); a mesma preparação
  (`_preparar_prompt`) serve à conferência prévia (`check_request`), que os tradutores chamam antes de abrir a
  resposta, inclusive em fluxo. O prompt preparado na conferência fica guardado pela forma exata do pedido e a geração
  do mesmo pedido o reaproveita (`_prompt_do_pedido`): um render do template e uma tokenização por pedido.
- Separar o raciocínio do modelo da resposta quando o prompt abre `<think>` (`llm_http_server.reasoning`, aplicado
  pelo mesmo envoltório antes das chamadas).
- Recusar no start o perfil com contexto por vaga acima de 262.144 que não tenha uma vaga só ou que passe do
  `max_position_embeddings` dos pesos (`conferir_contexto_do_perfil`, a mesma regra que o catálogo de perfis aplica).
- Devolver a recusa de uma vaga pelo motor (`recusado_seq`) como `RecusaMotor` (400 com `engine_refusal`) só daquela
  requisição, com a troca seguindo.

Dono da bancada: o `MotorReal` só é criado por ordem explícita (`--engine-config`), nunca como padrão nem por
fallback. Ao ligar, toma sem esperar a trava exclusiva da GPU; ocupada, recusa com erro explícito. A trava fica com o
motor enquanto houver troca aberta e é devolvida, com a troca e o canal, depois de `liberar_apos_ocioso_s` sem
requisição ou em `shut_down()`. Depois da ociosidade, a requisição seguinte a toma de novo, também sem esperar; depois
do `shut_down()`, também, mas só sem `intervalo_cessao_s`. Com ele ligado, o `shut_down()` fecha a sonda de vez e toda
troca nova, inclusive a do `start_engine`, é recusada como bancada ocupada, com o motivo "queue probe closed": o motor
desligado não volta a abrir troca. A pedido (`POST /api/motor/iniciar`, que as ferramentas de troca chamam depois das
conferências pós-partida), `start_engine` abre a troca pelo mesmo caminho do primeiro pedido, para o primeiro pedido
não pagar o preparo; a troca aberta assim segue a mesma política de ociosidade e de cessão.
Com `intervalo_cessao_s` (E17), quem pede a GPU tem precedência sobre a troca ociosa: um vigia consulta a cada
intervalo a sonda de cessão (evento global no Windows, trava de arquivo no Linux) e, com todas as vagas livres, fecha a
troca pelo EOF e solta a trava na hora; enquanto o sinal durar, troca nova é recusada como bancada ocupada.

Vagas (`vagas` da configuração, 1, 2 ou 4; `--slots` do `__main__` sobrepõe): o perfil `perfis_vagas["<N>"]` dá a
biblioteca do motor e o manifesto, lidos pelo caminho; o argv da troca é `argv_troca_lote` sobre o argv do manifesto,
com o `contexto=` do T por vaga, que vira `contexto_max`. Uma troca atende até N requisições ao mesmo tempo, cada uma
numa vaga, e o núcleo lê `capacidade` (N) para admitir N gerações; com todas as vagas ocupadas, a requisição espera na
fila do núcleo. O KV do prefixo é reaproveitado por vaga (`lote_prefixo_reaproveitado=vaga`, com a prontidão
terminada em `lote=<N> prefixo=vaga`): o HOST guarda em cada vaga o prefixo no último múltiplo de 2048 do prompt que
passou por ela, o condutor escolhe a vaga livre cujo prefixo guardado é prefixo exato do prompt novo e abre a sequência
com `entrar ... reaproveitar=<G> fnv=<hex>`, o prompt segue a partir de G pelo plano cortado na guarda
(`plano_prefill_reaproveitado`), a base prevista vai no `start` e a efetiva em `real_engine.reused_tokens` do `end`.

Subir o residente em modo serve (documentado, não executado por este módulo): `napkin-resident controle=<nome>
pesos=<dir> contexto=<contexto da carga> manter_vivo=1`, que grava o registro com o nome do controle e a identidade do
processo. Este adaptador só precisa do caminho desse registro e do perfil de vagas, com a biblioteca do motor compilada
no mesmo commit do residente.

@package napkin.server.motor
@llmdoc MotorReal: adaptador do residente (canal de controle, troca da biblioteca do motor, condutor multiplexado de 1,
        2 ou 4 vagas, tokenizador real e métricas do stderr). Transporte e tokenizador são injetáveis para os testes com
        um residente falso; em produção usa o transporte nativo do sistema e o tokenizador do checkpoint.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from llm_http_server.contract import (REFUSAL_CONTEXT_EXCEEDED, REFUSAL_ENGINE, REFUSAL_MEDIA_EXCEEDED,
                                      REFUSAL_VISION_MISSING, ROLES, Capabilities, Engine, InvalidRequest, Media,
                                      MediaBudget, output_budget)
from llm_http_server.reasoning import THINKING_END
from llm_http_server.tools import PreparedTools, parse_events, prepare_tools, validate_history

from ...pacote import _modelo_do_catalogo
from ...variantes import ler_manifesto
from .base import MODELO_PADRAO, id_no_modo_gdn, interpretar_modo_gdn_mxfp4
from .bancada_windows import (NOME_GPU, ErroSonda, ErroSondaFechada, PossePOSIX, PosseWindows, SondaPOSIX,
                              SondaWindows, nome_posse_modelo)
from .cache_trechos import CacheTrechos, CodificadorMensagens
from .condutor_lote import (CondutorLote, ErroLote, ErroSequenciaLote, OrcamentoRaciocinio,
                            conduzir_sequencia, estado_de_lote)
from .paginas_pdf import AVISO_PAGINA_EM_FERRAMENTA, DocumentoPreparado, preparar_pdf
from .preaquecimento_engram import PreaquecimentoEngram, PreaquecimentoRequisicao, pode_preaquecer
from .prefixo_kv import SUBBLOCO_PREFIXO, plano_prefill_reaproveitado
from .protocolo_lote import (FONTE_IMAGEM_PREFIXO, LOGPROBS_MAXIMO, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA, ROTAS_LOTE,
                             TEMPERATURA_MINIMA_ESTOCASTICA, ErroProtocoloLote, ImagemLinha, RecusaLinha,
                             RecusaSequencia, argv_troca_lote, conferir_prontidao_lote, ler_kv_pool_paginas,
                             ler_lugares_radix, ler_mtp_max_prontidao, linhas_imagem_max, pedaco_M8B)
from .visao import (TRIO_IMAGEM, IdsVisao, ImagemNoPrompt, ImagemPreparada, PromptTokenizado,
                    chave_identidade, ids_visao_do_tokenizador, imagem_de_bytes, limpar_cache_imagens)

VERSAO_MOTOR = "NAPKIN " + tomllib.loads(
    (Path(__file__).resolve().parents[3] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
"""Nome e versão publicados em `engine_version`, que o painel mostra ao lado da versão do servidor HTTP."""
MARCA_PRONTO = b"serve MTP pronto k=3 "
BLOCO_FIM_STDERR = 65536
BLOCO_EXTERNO = 2048
PEDACO_PREFILL_MISTRAL5 = 2048
"""Fatia de prefill do Mistral 5 quando há outra vaga gerando (`M_BLOCO_M5_E3 = 2048`, alinhada à guarda `SUBBLOCO_PREFIXO`)."""
DRAFTS_MTP = 3
TOP_P_MINIMO_ESTOCASTICO = 1e-7
"""Limiar inferior de `top_p` abaixo do qual o núcleo de massa acumulada contém apenas o token argmax (decodificação gulosa)."""
INTERVALO_SINAL_PREPARO_S = 5.0
# @llmdoc Saída do motor fora do protocolo. Antes de `separar_protocolo` (mk395_host.cpp), todo printf do motor vai ao
#   pipe de saída da troca: é ali que sai `RESULTADO host failed with exception: ...` quando a carga falha, com o stderr da
#   troca ainda vazio. Nenhuma resposta do protocolo começa por `RESULTADO ` (nenhum `return` de resposta em
#   `modo_serve.h` nem escrita no fluxo do protocolo do `mk395_host.cpp` usa esse prefixo). A sessão grava todas
#   essas linhas em ARQUIVO_FORA_PROTOCOLO na pasta da troca e cita no erro só as do intervalo da falha, no máximo
#   LINHAS_FORA_PROTOCOLO.
PREFIXO_FORA_PROTOCOLO = b"RESULTADO "
LINHAS_FORA_PROTOCOLO = 20
ARQUIVO_FORA_PROTOCOLO = "saida-fora-protocolo.txt"
# @llmdoc Prazo de espera por bytes novos no pipe de saída depois que o motor saiu (`SessaoTroca.drenar_saida`, que só
#   lê o que já chegou). O residente fecha o pipe ao voltar da troca, logo depois de mandar o `fim`, então o EOF chega
#   bem antes; o prazo só impede espera sem fim.
PRAZO_DRENAR_SAIDA_S = 5.0
MODO_LOTE = "batch"
"""Nome do modo publicado em `real_engine.mode` e `active_model.mode`, lidos pelo painel."""
# @llmdoc Prazo da prontidão nativa do motor (`aguardar_pronto`), contado depois dos pipes conectados. Cobre só
#   o preparo da troca: o prefill começa depois da prontidão (a prova de 257000 tokens do CONTEXTO-262K, R2b, mede o
#   prefill "desde a prontidão nativa"), e o preparo medido no HTTP (metricas.sqlite do SERVIDOR-HTTP-1170,
#   `preparo_ms`) ficou entre 16,3 s e 30,6 s, sem crescer com o prompt (18816 tokens: 17,9 s). 900 s é 29 vezes o
#   maior preparo medido; o prompt de 262144 tokens não muda esse prazo.
PRONTIDAO_S = 900.0
# @llmdoc Prazo para conseguir o canal de controle do residente: falha se outro cliente o segura.
PRAZO_CONTROLE_S = 30.0
# @llmdoc Prazo da resposta final do residente depois do EOF da entrada (`SessaoTroca.encerrar`). Só vale para o
#   encerramento depois da última resposta: todo `encerrar` chega depois do `fim` confirmado (prompt inteiro e saída já
#   respondidos, inclusive após interrupção, em que o resto do prompt é enviado antes) ou depois de uma recusa da
#   primeira linha. Nunca há prefill nem decode em curso nesse prazo, então ele não depende do contexto nem da saída.
PRAZO_FIM_TROCA_S = 120.0
# @llmdoc Números de vagas que o start aceita (`vagas` da configuração ou `--slots`), cada um com o seu perfil em
#   `perfis_vagas`. Outro valor é erro no start, nunca fallback.
VAGAS_ACEITAS = (1, 2, 4)
# @llmdoc Prompts preparados guardados entre a conferência prévia e a geração (`MotorReal._prompt_do_pedido`). A
#   requisição em curso não ocupa posição: a entrada sai do guarda no começo de `generate`. As posições
#   ficam com pedidos já conferidos que ainda não começaram a gerar (os que esperam na fila do núcleo) e com conferências
#   que nunca chegaram a gerar (por exemplo, SSE fechado antes de a fila chamar o motor), que só saem como as mais
#   antigas. Oito cobre duas vezes as 4 vagas do maior lote à espera; acima disso o mais antigo sai e a geração dele
#   prepara de novo, com o mesmo resultado. Cada entrada guarda os IDs do prompt (um prompt de 65536 tokens ocupa
#   cerca de 2,4 MB em lista Python).
PREPARADOS_MAXIMO = 8
# @llmdoc T por vaga dos perfis de lote, o `contexto=` do manifesto do perfil (fonte única: é com ele que o
#   motor da troca roda e é ele o `contexto_max` anunciado): B2 a 131072 e B4 a 65536 couberam no cabimento de 30/11
#   (Flash-Next), o Qwen4 serve B4 a 131072 e mediu B2 a 262144 na bancada (Frente 2 de 08/12, troca
#   5_OTIM_B2_262K), e o perfil de uma vaga do `-fast` roda a 262144; o formato aceita os três para qualquer N, e nada
#   os compara com o contexto da carga. Se um perfil cabe na memória, quem diz é a prova física dele, não esta lista.
CONTEXTOS_PERFIL_LOTE = (1048576, 524288, 262144, 131072, 65536)
# @llmdoc Maior contexto por vaga aceito com mais de uma vaga sem pool compartilhado: com pool KV paginado
#   compartilhado (`pool_compartilhado=True`, padrão em lote Qwen), várias vagas podem operar até `1.048.576` tokens
#   (respeitando `max_position_embeddings * yarn_fator`).
CONTEXTO_MAXIMO_VARIAS_VAGAS = 262144
CHAVES_PERFIL_VAGAS = ("motor_dll", "manifesto_referencia", "lote_rota", "lote_pedaco_M8B", OPCAO_PREFIXO_LOTE)
# @llmdoc Chaves do topo da configuração que o `napkin serve` grava para outros leitores (os
#   benchmarks). O motor as aceita e não as usa: a biblioteca e o manifesto da troca são os do perfil de vagas.
CHAVES_DE_OUTROS_LEITORES = ("manifesto_referencia", "motor_dll")
CHAVES_OPCIONAIS_PERFIL_VAGAS = ("dflash2_pesos", "lote_kv_paginas", "kv_cache", "motor_nativo", "yarn_fator", "kv_preguicoso",
                                 "orcamento_gpu_mb", "orcamento_ram_gb", "multi_residente", "quente_linhas")

_TRAVA_CONTADORES_PROCESSO = threading.Lock()
_CONTADOR_TROCAS_PROCESSO = itertools.count(1)
_CONTADOR_SECOES_PROCESSO = itertools.count(1)


def _proximo_ordinal_troca_processo() -> int:
    """Devolve um ordinal monotônico por processo para diretórios de troca concorrentes."""
    with _TRAVA_CONTADORES_PROCESSO:
        return next(_CONTADOR_TROCAS_PROCESSO)


def _proximo_ordinal_secao_processo() -> int:
    """Devolve um ordinal monotônico por processo para seções de memória compartilhada de visão."""
    with _TRAVA_CONTADORES_PROCESSO:
        return next(_CONTADOR_SECOES_PROCESSO)


def _validar_orcamento_gpu_mb(valor: object, onde: str) -> int:
    """Valida `orcamento_gpu_mb` como inteiro positivo em MiB."""
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        raise ValueError(f"{onde} must be an integer >= 1 MiB: {valor!r}")
    return int(valor)


def _validar_orcamento_ram_gb(valor: object, onde: str) -> int | float:
    """Valida `orcamento_ram_gb` como número real finito positivo em GiB."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(float(valor)) or float(valor) <= 0:
        raise ValueError(f"{onde} must be a positive finite number in GiB: {valor!r}")
    return int(valor) if isinstance(valor, int) or float(valor).is_integer() else float(valor)


def _validar_multi_residente(valor: object, onde: str) -> bool:
    """Valida `multi_residente` como booleano ou inteiro `0`/`1`."""
    if isinstance(valor, bool):
        return valor
    if isinstance(valor, int) and valor in (0, 1):
        return bool(valor)
    raise ValueError(f"{onde} accepts only a boolean or 0/1: {valor!r}")


def _definir_opcao_argv(argv: list[str], chave: str, valor: str) -> list[str]:
    """Define ou substitui `chave=valor` em `argv[1:]` preservando a unicidade exigida por `opcoes_argv`."""
    prefixo = f"{chave}="
    saida = [argv[0]]
    substituiu = False
    for item in argv[1:]:
        if item.startswith(prefixo):
            if not substituiu:
                saida.append(f"{chave}={valor}")
                substituiu = True
        else:
            saida.append(item)
    if not substituiu:
        saida.append(f"{chave}={valor}")
    return saida

_RE_FALTAS = re.compile(r"^engram_leitura_linhas .*?\bfaltas=(\d+)")
_RE_MTP = re.compile(r"^mtp verificado .*?\bdrafts_aceitos=(\d+)(?: .*?\blimite=(\d+))?")
_RE_ADAPT_T8 = re.compile(r"^mtp adaptativo_t8 .*?\baceitos=(\d+)(?: .*?\blimite_t8=(\d+))?")


class ErroResidente(RuntimeError):
    """Falha de conversa com o residente ou com o motor da troca.

    @llmdoc Sempre explícita: vira evento `error` em `generate` e fica registrada em `state()["real_engine"]`.
    """


class BancadaOcupada(ErroResidente):
    """Recusa transitória ao tomar a trava, antes de abrir qualquer troca.

    @llmdoc Preserva o erro do pedido sem declarar falha persistente do residente.
    """


class ErroPublicacaoImagens(RuntimeError):
    """Falha ao pôr os pixels das imagens de uma requisição na seção de memória compartilhada.

    @llmdoc Erro só daquela requisição (evento `error`, 500 no tradutor): a seção é do processo do servidor e nada foi
            mandado ao HOST, então o condutor e a troca seguem sãos e o motor não vai a `erro`. Exemplos: arquivo de
            paginação sem espaço, nome da seção já existente, falta de memória ao montar o BF16.
    """


class RecusaMotor(InvalidRequest):
    """O motor recusou uma linha do protocolo de uma vaga (`recusado_seq <s> <motivo>` ou `recusado <motivo>`).

    @llmdoc A recusa vale só para a requisição daquela vaga, que sai como 400 (`engine_refusal`), e a troca segue.
    """

    def __init__(self, motivo: str, vaga: int) -> None:
        """Guarda o motivo dado pelo motor.

        @param motivo texto ASCII depois de `recusado ` ou de `recusado_seq <s> `.
        @param vaga vaga recusada.
        @return None
        @llmdoc A mensagem leva o motivo para o cliente e diz o escopo da recusa, em inglês como as demais recusas 400
                (`InvalidRequest`); o motivo é o texto do motor, sem tradução.
        """
        super().__init__(REFUSAL_ENGINE, "engine refused the request in batch slot %d (the exchange continues) without "
                                         "changing state: %s" % (vaga, motivo))
        self.motivo = motivo
        self.vaga = vaga


class ContextoForaDaRegra(ValueError):
    """Perfil de vagas e contexto que fere a regra do contexto acima de CONTEXTO_MAXIMO_VARIAS_VAGAS.

    @llmdoc Levantada por `conferir_contexto_do_perfil`: contexto por vaga acima de 262.144 com mais de uma vaga, ou
            acima do `max_position_embeddings` dos pesos. É ValueError, então o construtor do `MotorReal` recusa o start
            como qualquer configuração inválida; o catálogo de perfis e a troca pelo seletor leem `vagas`, `contexto` e
            `limite_pesos` para dizer o motivo em inglês.
    """

    def __init__(self, vagas: int, contexto: int, limite_pesos: int | None = None) -> None:
        """Guarda o perfil recusado e, quando o motivo é o dos pesos, o limite deles.

        @param vagas número de vagas do perfil.
        @param contexto contexto por vaga do perfil, em tokens.
        @param limite_pesos `max_position_embeddings` dos pesos quando o contexto passa dele; None quando a recusa é
               por haver mais de uma vaga.
        @return None
        @llmdoc A mensagem (em português, como as demais recusas do construtor) diz a regra inteira.
        """
        if limite_pesos is None:
            mensagem = ("contexto=%d per slot with vagas=%d: above %d tokens the profile is accepted only with vagas=1"
                        % (contexto, vagas, CONTEXTO_MAXIMO_VARIAS_VAGAS))
        else:
            mensagem = ("contexto=%d above the weights' max_position_embeddings=%d: the profile context cannot "
                        "exceed the model's position limit" % (contexto, limite_pesos))
        super().__init__(mensagem)
        self.vagas = vagas
        self.contexto = contexto
        self.limite_pesos = limite_pesos


class LimiteDosPesosIlegivel(ValueError):
    """O `max_position_embeddings` do `config.json` dos pesos não pôde ser lido para um perfil acima de 262.144.

    @llmdoc Levantada por `max_posicoes_dos_pesos` (arquivo ilegível, JSON inválido ou campo ausente) e por
            `conferir_contexto_do_perfil` (perfil sem pasta de pesos). É ValueError, como as demais recusas da
            configuração no construtor do `MotorReal`; o catálogo a distingue para dizer, em inglês, que o arquivo
            em falta é o `config.json` dos pesos, e não a configuração nem o manifesto.
    """


def max_posicoes_dos_pesos(pasta_pesos: str) -> int:
    """Lê o limite máximo de posições de `config.json` (ou `params.json` em checkpoints Tekken/Mistral) de uma pasta de pesos.

    @param pasta_pesos pasta do checkpoint (caminho Windows ou POSIX).
    @return int o limite de posições do modelo de texto: `text_config.max_position_embeddings` quando o `config.json`
            tem `text_config` (modelos multimodais, como os dois Qwen do catálogo), `max_position_embeddings` /
            `max_seq_len` do topo, ou `1048576` quando um checkpoint Tekken/Mistral possui `params.json` válido sem
            chave explícita de limite de sequência.
    @throws LimiteDosPesosIlegivel `config.json` e `params.json` ilegíveis (a falha de leitura vai encadeada), JSON
            inválido ou campo ausente, não inteiro ou menor que 1.
    @llmdoc Só é lido para perfis acima de CONTEXTO_MAXIMO_VARIAS_VAGAS (`conferir_contexto_do_perfil`), então os
            perfis de até 262.144 não ganham leitura nem falha nova.
    """
    raiz_pesos = _caminho_leitura_local(pasta_pesos)
    caminho = raiz_pesos / "config.json"
    caminho_params = raiz_pesos / "params.json"
    usando_params = False
    try:
        configuracao = json.loads(caminho.read_text(encoding="utf-8"))
    except FileNotFoundError as erro_cfg:
        if not caminho_params.is_file():
            raise LimiteDosPesosIlegivel("weights config.json unreadable: %s (%s)" % (caminho, erro_cfg)) from erro_cfg
        try:
            configuracao = json.loads(caminho_params.read_text(encoding="utf-8"))
            usando_params = True
        except (OSError, json.JSONDecodeError) as erro_p:
            raise LimiteDosPesosIlegivel("weights params.json unreadable: %s (%s)" % (caminho_params, erro_p)) from erro_p
    except OSError as erro:
        raise LimiteDosPesosIlegivel("weights config.json unreadable: %s (%s)" % (caminho, erro)) from erro
    except json.JSONDecodeError as erro:
        raise LimiteDosPesosIlegivel("weights config.json unreadable as JSON: %s (%s)" % (caminho, erro)) from erro
    texto = configuracao.get("text_config") if isinstance(configuracao, dict) else None
    origem = texto if isinstance(texto, dict) else configuracao
    limite = None
    if isinstance(origem, dict):
        for chave in ("max_position_embeddings", "max_seq_len", "sliding_window"):
            cand = origem.get(chave)
            if not isinstance(cand, bool) and isinstance(cand, int) and cand >= 1:
                if chave != "sliding_window":
                    limite = cand
                    break
    if limite is None and usando_params and isinstance(configuracao, dict) and isinstance(configuracao.get("dim"), int):
        return 1048576
    if isinstance(limite, bool) or not isinstance(limite, int) or limite < 1:
        alvo = caminho_params if usando_params else caminho
        raise LimiteDosPesosIlegivel("weights metadata without a positive integer max_position_embeddings: %s (%r)"
                                     % (alvo, limite))
    return limite


def conferir_contexto_do_perfil(vagas: int, contexto: int, pasta_pesos: str | None, *,
                                pool_compartilhado: bool = False, yarn_fator: float = 1.0) -> None:
    """Aplica a regra do contexto acima de CONTEXTO_MAXIMO_VARIAS_VAGAS a um perfil de vagas.

    @param vagas número de vagas do perfil.
    @param contexto contexto por vaga, em tokens (o `contexto=` do argv da troca).
    @param pasta_pesos pasta dos pesos do perfil, o `pesos=` do argv da troca, ou None quando o argv não o traz.
    @param pool_compartilhado verdadeiro quando o lote opera sobre o pool KV paginado compartilhado (desbloqueia
           múltiplas vagas acima de 262.144 tokens até `max_position_embeddings * yarn_fator`).
    @param yarn_fator fator YaRN explícito (`1.0` = nativo; `> 1.0` = extensão opt-in).
    @return None com o perfil dentro da regra.
    @throws ContextoForaDaRegra contexto acima de 262.144 com mais de uma vaga sem pool compartilhado, ou acima do
            `max_position_embeddings * yarn_fator` dos pesos; LimiteDosPesosIlegivel sem pasta dos pesos ou
            `config.json` ilegível.
    """
    if contexto <= CONTEXTO_MAXIMO_VARIAS_VAGAS:
        return
    if vagas != 1 and not pool_compartilhado:
        raise ContextoForaDaRegra(vagas, contexto)
    if not pasta_pesos:
        raise LimiteDosPesosIlegivel("contexto=%d above %d requires pesos= in the session argv to read "
                                     "max_position_embeddings" % (contexto, CONTEXTO_MAXIMO_VARIAS_VAGAS))
    limite = max_posicoes_dos_pesos(pasta_pesos)
    limite_efetivo = int(limite * float(yarn_fator))
    if contexto > limite_efetivo:
        raise ContextoForaDaRegra(vagas, contexto, limite_efetivo)


def texto_falha(erro: BaseException) -> str:
    """Texto público de uma falha do motor, sem o nome da classe Python.

    @param erro exceção vista pelo motor.
    @return str a mensagem da exceção; o nome da classe só quando a mensagem é vazia.
    @llmdoc O nome da classe é identificador nosso (`ErroResidente`, `ErroLote`, em português) e não deve chegar ao
            cliente da API nem ao `last_error` que o painel mostra; a mensagem já diz o que aconteceu. Exceção sem
            texto (por exemplo `TimeoutError()`) fica com o nome, para nunca sair mensagem vazia.
    """
    return str(erro) or type(erro).__name__


def escrever_tudo(arquivo, dados: bytes) -> None:
    """Escreve todos os bytes num arquivo sem buffer (pipe ou socket), repetindo escritas parciais.

    @param arquivo objeto binário sem buffer com `write` que devolve quantos bytes escreveu.
    @param dados bytes a escrever.
    @return None
    @throws OSError destino fechado; ErroResidente escrita que não avança.
    @llmdoc Escrita bruta pode aceitar só parte dos bytes; uma linha do protocolo nunca pode sair pela metade.
    """
    vista = memoryview(dados)
    while vista:
        escritos = arquivo.write(vista)
        if not escritos:
            raise ErroResidente("write to the resident made no progress")
        vista = vista[escritos:]


def ler_registro_compartilhado(caminho: str | os.PathLike) -> dict:
    """Lê e confere o registro da carga compartilhada gravado pelo nascimento do residente.

    @param caminho caminho do `compartilhado.json` (por exemplo C:\\mk395\\campanha\\<carga>\\compartilhado.json).
    @return dict registro com `controle`, `identidade_servidor_controle` ({PID, criacao_FILETIME}) e, quando houver,
            `contrato_carga` ({pesos, contexto}).
    @throws OSError arquivo ilegível; ValueError JSON sem o nome do controle ou sem PID e criação do servidor dele.
    @llmdoc Só leitura de arquivo: não abre o canal nem toca no processo. O nome do controle e o par PID mais FILETIME
            são usados para abrir o canal certo; o `contrato_carga` não é comparado com nada.
    """
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    identidade = dados.get("identidade_servidor_controle") or {}
    if not isinstance(dados.get("controle"), str) or not dados["controle"]:
        raise ValueError("shared registry without a control name: %s" % caminho)
    if not isinstance(identidade.get("PID"), int) or not isinstance(identidade.get("criacao_FILETIME"), int):
        raise ValueError("shared registry without the control server PID and creation time: %s" % caminho)
    return dados


def argv_de_manifesto(caminho: str | os.PathLike) -> list[str]:
    """Extrai o argv de serve de um `manifesto.json` de captura de referência, sem o plano textual.

    @param caminho manifesto com `argumentos_HOST` (gravado pelo medidor ou pelo `--so-receita`).
    @return list[str] argv do manifesto.
    @throws OSError leitura recusada; ValueError manifesto sem argv.
    """
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    argv = dados.get("argumentos_HOST")
    if not isinstance(argv, list) or len(argv) < 2:
        raise ValueError("manifest without argumentos_HOST: %s" % caminho)
    return list(argv)


def opcoes_argv(argv: list[str]) -> dict:
    """Mapa chave=valor das opções do argv do serve (a partir de `argv[1]`, 100% sem HSACO posicional).

    @param argv argv completo (`[biblioteca, chave=valor, ...]`).
    @return dict chave -> valor.
    @throws ValueError argumento sem `=` (incluindo eventual caminho `.hsaco` legado) ou chave repetida.
    @llmdoc Mesma leitura do HOST (`ler_opcoes`): recusa fail-loud qualquer argumento posicional sem `=` em `argv[1:]`,
            impedindo reabertura silenciosa de módulo HSACO. Chave repetida seria ambígua e é recusada.
    """
    opcoes = {}
    for argumento in argv[1:]:
        chave, separador, valor = argumento.partition("=")
        if not separador or not chave:
            raise ValueError("serve argument without key=value: %r" % argumento)
        if chave in opcoes:
            raise ValueError("repeated serve option: %s" % chave)
        opcoes[chave] = valor
    return opcoes


def opcoes_argv_serve(argv: list[str]) -> dict:
    """Lê as opções do argv do serve e recusa as que o próprio servidor não sabe conduzir.

    @param argv argv do serve (o [0] o residente troca pela biblioteca do motor; o [1..] são estritamente `chave=valor`).
    @return dict opções do argv.
    @throws ValueError argv sem executável/opções, argumento posicional sem `=`, modo diferente de serve ou opção
            malformada.
    @llmdoc Só a forma que o servidor usa para montar as linhas de cada requisição. Os pesos e o contexto não são
            comparados com o registro da carga; os pesos vêm dos bancos do residente e o `pesos=` do argv só monta
            o plano do motor.
    """
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("serve argv requires a list of non-empty strings with executable and options")
    opcoes = opcoes_argv(argv)
    if opcoes.get("modo") != "serve":
        raise ValueError("real engine argv requires modo=serve")
    return opcoes


def extrair_metricas_stderr(texto: str, seq: int) -> dict:
    """Extrai do stderr de uma requisição as métricas que o motor publica.

    @param texto linhas completas do stderr da troca escritas durante a requisição.
    @param seq vaga: só contam as linhas que terminam em ` seq=<vaga>`.
    @return dict `engram_faltas` (soma de `faltas=` das linhas `engram_leitura_linhas`), `mtp_drafts_aceitos` (soma dos
            drafts aceitos em `mtp verificado` e `mtp adaptativo_t8`), `mtp_drafts_propostos` (soma dos drafts
            propostos correspondentes) e `mtp_verificacoes` (quantidade total dessas linhas). Grandeza sem nenhuma
            linha fica None, nunca 0.
    @llmdoc As faltas do Engram só aparecem no prefill grande; o decode não publica o nível quente. O motor põe
            ` seq=<s>` no fim das linhas `mtp verificado`, `mtp adaptativo_t8` e `engram_leitura_linhas`.
    """
    faltas, aceitos, propostos, verificacoes = [], [], [], 0
    sufixo = " seq=%d" % seq
    for linha in texto.splitlines():
        if not linha.rstrip().endswith(sufixo):
            continue
        if (m := _RE_FALTAS.match(linha)):
            faltas.append(int(m.group(1)))
        elif (m := _RE_MTP.match(linha)):
            ac = int(m.group(1))
            lim = int(m.group(2)) if m.group(2) is not None else (DRAFTS_MTP + 1)
            prop = max(0, min(DRAFTS_MTP, lim - 1))
            aceitos.append(min(ac, prop))
            propostos.append(prop)
            verificacoes += 1
        elif (m := _RE_ADAPT_T8.match(linha)):
            ac = int(m.group(1))
            lim = int(m.group(2)) if m.group(2) is not None else 8
            prop = max(0, min(7, lim - 1))
            aceitos.append(min(ac, prop))
            propostos.append(prop)
            verificacoes += 1
    return {
        "engram_faltas": sum(faltas) if faltas else None,
        "mtp_drafts_aceitos": sum(aceitos) if aceitos else None,
        "mtp_drafts_propostos": sum(propostos) if propostos else None,
        "mtp_verificacoes": verificacoes,
    }


def conferir_perfis_vagas(perfis) -> dict:
    """Confere a forma do bloco `perfis_vagas` da configuração, sem ler arquivo nenhum.

    @param perfis valor de `perfis_vagas`: dict com as chaves "1", "2" e/ou "4", cada uma com todas as chaves de
           CHAVES_PERFIL_VAGAS e, opcionalmente, as de CHAVES_OPCIONAIS_PERFIL_VAGAS.
    @return dict o próprio bloco, conferido.
    @throws ValueError chave de vaga fora de "1", "2" e "4", entrada sem as chaves obrigatórias ou com chave
            desconhecida, caminho vazio, `lote_rota` fora de ROTAS_LOTE, `lote_pedaco_M8B` fora da faixa do HOST ou
            `lote_prefixo_reaproveitado` diferente de "vaga".
    @llmdoc Os blocos dos outros números de vagas são conferidos na forma e não alteram nada. O argv só é conferido
            para o perfil escolhido, no construtor do MotorReal, inclusive o `contexto=` do manifesto (T por vaga) e o
            pedaço dentro dele.
    """
    if not isinstance(perfis, dict) or not perfis or not set(perfis) <= {str(n) for n in VAGAS_ACEITAS}:
        raise ValueError("perfis_vagas requires an object with the keys \"1\", \"2\" and/or \"4\": %r" % (perfis,))
    exigidas = set(CHAVES_PERFIL_VAGAS)
    aceitas = exigidas | set(CHAVES_OPCIONAIS_PERFIL_VAGAS)
    for chave, perfil in perfis.items():
        if not isinstance(perfil, dict) or not exigidas <= set(perfil) or not set(perfil) <= aceitas:
            raise ValueError("perfis_vagas.%s requires the keys %s and besides them accepts only %s"
                             % (chave, ", ".join(CHAVES_PERFIL_VAGAS), ", ".join(CHAVES_OPCIONAIS_PERFIL_VAGAS)))
        eh_mistral5 = perfil.get("motor_nativo") == "mistral5"
        eh_glimmer15 = perfil.get("motor_nativo") == "glimmer15"
        if "motor_nativo" in perfil and not (eh_mistral5 or eh_glimmer15):
            raise ValueError("perfis_vagas.%s.motor_nativo accepts only 'mistral5' or 'glimmer15': %r"
                             % (chave, perfil["motor_nativo"]))
        if perfil[OPCAO_PREFIXO_LOTE] != PREFIXO_POR_VAGA:
            raise ValueError("perfis_vagas.%s.%s accepts only %r: %r"
                             % (chave, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA, perfil[OPCAO_PREFIXO_LOTE]))
        for nome in ("motor_dll", "manifesto_referencia", "dflash2_pesos"):
            if nome in perfil and (not isinstance(perfil[nome], str) or not perfil[nome]):
                raise ValueError("perfis_vagas.%s.%s requires a non-empty path" % (chave, nome))
        if "lote_kv_paginas" in perfil:
            kv_pag = perfil["lote_kv_paginas"]
            if isinstance(kv_pag, bool) or not isinstance(kv_pag, int) or not 256 <= kv_pag <= 262143:
                raise ValueError("perfis_vagas.%s.lote_kv_paginas must be an integer from 256 to 262143: %r"
                                 % (chave, kv_pag))
        if "yarn_fator" in perfil:
            yf = perfil["yarn_fator"]
            if isinstance(yf, bool) or not isinstance(yf, (int, float)) or not (1.0 <= float(yf) <= 16.0):
                raise ValueError("perfis_vagas.%s.yarn_fator must be between 1.0 and 16.0: %r" % (chave, yf))
        if "kv_cache" in perfil:
            kv_fmt = perfil["kv_cache"]
            if kv_fmt not in ("bf16", "fp8"):
                raise ValueError("perfis_vagas.%s.kv_cache accepts only 'bf16' or 'fp8': %r" % (chave, kv_fmt))
        if "orcamento_gpu_mb" in perfil and perfil["orcamento_gpu_mb"] is not None:
            _validar_orcamento_gpu_mb(perfil["orcamento_gpu_mb"], f"perfis_vagas.{chave}.orcamento_gpu_mb")
        if "orcamento_ram_gb" in perfil and perfil["orcamento_ram_gb"] is not None:
            _validar_orcamento_ram_gb(perfil["orcamento_ram_gb"], f"perfis_vagas.{chave}.orcamento_ram_gb")
        if "multi_residente" in perfil and perfil["multi_residente"] is not None:
            _validar_multi_residente(perfil["multi_residente"], f"perfis_vagas.{chave}.multi_residente")
        if "quente_linhas" in perfil and perfil["quente_linhas"] is not None:
            ql = perfil["quente_linhas"]
            if isinstance(ql, bool) or not isinstance(ql, int) or ql < 0:
                raise ValueError(f"perfis_vagas.{chave}.quente_linhas must be an integer >= 0: {ql!r}")
        if perfil["lote_rota"] not in ROTAS_LOTE:
            raise ValueError("perfis_vagas.%s.lote_rota accepts only %s" % (chave, ", ".join(ROTAS_LOTE)))
        pedaco = perfil["lote_pedaco_M8B"]
        if isinstance(pedaco, bool) or not isinstance(pedaco, int):
            raise ValueError("perfis_vagas.%s.lote_pedaco_M8B must be an integer: %r" % (chave, pedaco))
        pedaco_M8B({"prefill_pedaco_M8B": str(pedaco)})
        if eh_mistral5 and perfil.get("kv_cache") != "fp8":
            raise ValueError("perfis_vagas.%s with motor_nativo='mistral5' requires kv_cache='fp8'" % chave)
    return perfis


def esforcos_do_modelo(familia_ui: str, formato: str) -> tuple[str, ...]:
    """Níveis de raciocínio que o modelo aceita, que o chat e as APIs oferecem.

    @param familia_ui `ui_family` do modelo ativo.
    @param formato `"qwen"`, `"mistral"` ou `"glimmer"`.
    @return tuple[str, ...] níveis, do maior para o menor.
    @llmdoc No Mistral, a lista é a de `model_settings_builder` do `tekken.json`. No Muse Glimmer 1.5, os 4 níveis de
            `MAPA_ESFORCO_RACIOCINIO` do `chat_template.jinja`. Nos Qwen, a que o chat template do checkpoint confere.
    """
    if formato == "mistral":
        return ("max", "high", "low")
    if formato == "glimmer":
        return ("xhigh", "high", "medium", "low")
    return ("xhigh", "high", "low") if familia_ui == "qwen4-35b-a3b" else ("xhigh", "medium", "low")


def padroes_amostragem_do_modelo(formato: str) -> dict[str, float | int]:
    """Padrões oficiais de amostragem de cada família de checkpoint quando omitidos pelo cliente HTTP.

    @param formato `"qwen"`, `"mistral"` ou `"glimmer"`.
    @return dict[str, float | int] dicionário novo com `temperature`, `top_p` e, quando oficial da família, `top_k`.
    @llmdoc Valores medidos nos `generation_config.json` oficiais de `qwen4-35b-a3b` e `qwen3.8-flash-next`
            (`temperature=1.0, top_p=0.95, top_k=20`), `muse-glimmer-1.5` (`temperature=1.0, top_p=0.95, top_k=64`)
            e na especificação oficial do `mistral-5-nano` (`temperature=1.0, top_p=1.0`, sem `min_p`, que não é
            anunciado em `Capabilities.parameters`). Qualquer valor explícito enviado pelo cliente prevalece em
            `llm_http_server.translators.read_sampling`.
    """
    if formato == "mistral":
        return {"temperature": 1.0, "top_p": 1.0}
    if formato == "glimmer":
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def template_suporta_add_vision_id(pasta_pesos: str | None, familia_ui: str | None = None) -> bool:
    """Indica se o chat template Jinja de um checkpoint Qwen implementa a variável `add_vision_id`.

    @param pasta_pesos pasta do checkpoint declarada no perfil ou no tokenizador, ou None.
    @param familia_ui identificador `ui_family` do modelo ativo, usado apenas quando a pasta sintética de testes em CPU
           não possui `tokenizer_config.json` nem `chat_template.jinja` no disco.
    @return bool verdadeiro somente quando o template do checkpoint referencia `add_vision_id`.
    @throws OSError falha de leitura em arquivo de configuração existente; json.JSONDecodeError JSON malformado em
            `tokenizer_config.json` existente.
    @llmdoc Inspeciona `chat_template` em `tokenizer_config.json` (mesma fonte que `serve_395.montar_prompt` compila) e,
            na ausência dessa chave, `chat_template.jinja`. Apenas checkpoints cujo template real numera imagens
            (`Picture 1: `, como `qwen3.8-flash-next`) anunciam `add_vision_id` em `http_features`.
    """
    if pasta_pesos:
        raiz = _caminho_leitura_local(pasta_pesos)
        caminho_cfg = raiz / "tokenizer_config.json"
        if caminho_cfg.is_file():
            cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
            modelo = cfg.get("chat_template") if isinstance(cfg, dict) else None
            if isinstance(modelo, str) and modelo:
                return "add_vision_id" in modelo
            if isinstance(modelo, list):
                return any(
                    isinstance(item, dict) and "add_vision_id" in str(item.get("template") or "")
                    for item in modelo
                )
        caminho_jinja = raiz / "chat_template.jinja"
        if caminho_jinja.is_file():
            return "add_vision_id" in caminho_jinja.read_text(encoding="utf-8")
    return familia_ui == "qwen3.8-flash-next"


def _aceita_opcoes_midia(funcao: Callable) -> str | None:
    """Nome do parâmetro opcional de opções de mídia aceito por `funcao`, ou None se não suportado.

    @param funcao função de preparo de mídia (`imagem_de_bytes` ou `preparar_pdf`).
    @return str | None `"opcoes"` ou `"options"` quando presente na assinatura; None caso contrário.
    @llmdoc Inspeciona `inspect.signature(funcao)` em tempo de execução para repassar `media_item.options` apenas
            quando suportado pela implementação de visão carregada.
    """
    parametros = inspect.signature(funcao).parameters
    if "opcoes" in parametros:
        return "opcoes"
    if "options" in parametros:
        return "options"
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parametros.values()):
        return "opcoes"
    return None


def _conteudo_template(papel: str, conteudo) -> str | list[dict]:
    """Conteúdo de uma mensagem do contrato na forma que o chat template consome.

    @param papel papel da mensagem (já conferido em `ROLES`).
    @param conteudo texto, ou lista de partes `{"type": "text", "text"}` e `{"type": "media", "media"}`.
    @return str | list[dict] o próprio texto, ou a lista de itens `{"type": "text", "text"}` e
            `{"type": "image", "imagem": ImagemPreparada}` na ordem das partes; um PDF dá um item por texto ou página.
    @throws ValueError conteúdo que não é texto nem lista de partes válidas, ou imagem fora de mensagem `user` ou
            `tool`.
    @llmdoc Os dois templates (Flash-Next e Qwen4) aceitam esses itens: o texto entra sem separador e cada imagem
            vira `<|vision_start|><|image_pad|><|vision_end|>`, expandido depois em `visao.montar_ids_prompt`. O Mistral só
            aceita imagem em mensagem `user`: a página escaneada de um PDF devolvido por ferramenta vira um aviso, porque a
            recusa derrubaria também todos os turnos seguintes da conversa.
    """
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list) or not conteudo:
        raise ValueError("invalid message: role %r, content %s" % (papel, type(conteudo).__name__))
    itens = []
    for parte in conteudo:
        tipo = parte.get("type") if isinstance(parte, dict) else None
        if tipo == "text" and isinstance(parte.get("text"), str):
            itens.append({"type": "text", "text": parte["text"]})
        elif tipo == "media" and isinstance(parte.get("media"), (ImagemPreparada, DocumentoPreparado)):
            if papel not in ("user", "tool"):
                raise ValueError("images are only accepted in user and tool messages (got %s)" % papel)
            partes = _partes_da_midia(parte["media"])
            if papel == "tool" and isinstance(parte["media"], DocumentoPreparado):
                partes = tuple(AVISO_PAGINA_EM_FERRAMENTA if getattr(p, "formato", None) == "pixtral" else p for p in partes)
            itens.extend({"type": "text", "text": item} if isinstance(item, str) else {"type": "image", "imagem": item}
                         for item in partes)
        else:
            raise ValueError("invalid content part in message %s: %r" % (papel, parte))
    return itens


def _partes_da_midia(midia: ImagemPreparada | DocumentoPreparado) -> tuple[str | ImagemPreparada, ...]:
    """Textos e imagens de uma mídia preparada, na ordem.

    @param midia o que `MotorReal.prepare_media` devolveu.
    @return tuple[str | ImagemPreparada, ...] a própria imagem, ou as partes do PDF.
    """
    return midia.partes if isinstance(midia, DocumentoPreparado) else (midia,)


def tem_imagens(pedido: dict) -> bool:
    """Diz se alguma mensagem do pedido traz parte de imagem.

    @param pedido dict do contrato.
    @return bool
    @llmdoc Decide o caminho do prompt com imagens (`TokenizadorCheckpoint.preparar_prompt`) e a recusa
            `vision_missing` fora do lote com torre.
    """
    return any(isinstance(m, dict) and isinstance(m.get("content"), list)
               and any(isinstance(p, dict) and p.get("type") == "media" for p in m["content"])
               for m in pedido.get("messages") or [])


def tokens_imagem_do_pedido(pedido: dict, formato: str = "qwen") -> int:
    """Soma dos tokens visuais das imagens do pedido conforme a regra do modelo servido.

    @param pedido dict do contrato (só `mensagens` é lido).
    @param formato `"qwen"` (padrão) ou `"pixtral"`: quando `"pixtral"` e uma imagem chegou em formato `"qwen"`,
           calcula os tokens reais pelo tamanho original via `visao.tokens_da_imagem(..., formato="pixtral")`.
    @return int soma de tokens de imagem do prompt; 0 sem imagem.
    @llmdoc Garante que `_exigir_visao` use sempre a régua do modelo servido (nunca recusando imagens Pixtral válidas
            pelo `smart_resize` do Qwen).
    """
    from .visao import tokens_da_imagem as _tokens_da_imagem

    total = 0
    for mensagem in pedido.get("messages") or []:
        if not isinstance(mensagem, dict) or not isinstance(mensagem.get("content"), list):
            continue
        for parte in mensagem["content"]:
            if not isinstance(parte, dict) or parte.get("type") != "media":
                continue
            for img in _partes_da_midia(parte["media"]):
                if isinstance(img, str):
                    continue
                if formato == "pixtral" and getattr(img, "formato", "qwen") != "pixtral":
                    total += _tokens_da_imagem(img.altura_original, img.largura_original, formato="pixtral")
                else:
                    total += img.tokens
    return total


def _ler_preservar_raciocinio(variaveis_template: dict | None) -> bool:
    """Lê e valida a preferência booleana opcional `preserve_thinking` das variáveis de template do pedido.

    @param variaveis_template dicionário `template_variables` do pedido, ou None.
    @return bool falso somente quando `preserve_thinking` vier explicitamente `False`; verdadeiro nos demais casos.
    @throws ValueError quando `preserve_thinking` vier com tipo diferente de `bool` e `None`.
    @llmdoc Permite que chamadas diretas a `MotorReal.count_tokens` e `MotorReal.generate` apliquem o mesmo corte
            cronológico de raciocínio anterior ao último turno `user` que `preparar_historico` aplica nas rotas HTTP.
    """
    if not variaveis_template or "preserve_thinking" not in variaveis_template:
        return True
    valor = variaveis_template["preserve_thinking"]
    if valor is None:
        return True
    if not isinstance(valor, bool):
        raise ValueError("preserve_thinking must be a boolean: %r" % (valor,))
    return valor


def _validar_orcamento_raciocinio(pedido: dict) -> int | None:
    """Valida e normaliza `thinking_budget` do pedido sem converter `0` em `None`.

    @param pedido dict do contrato.
    @return int | None inteiro `>= 0` quando presente no pedido (preservando `0` explicitamente); `None` quando ausente.
    @throws ValueError quando `thinking_budget` não é inteiro `>= 0` (ou é `bool`).
    @llmdoc Corrige a coerção por verdade lógica onde `0` virava `None` (ilimitado).
    """
    tb = pedido.get("thinking_budget")
    if tb is None:
        return None
    if isinstance(tb, bool) or not isinstance(tb, int) or tb < 0:
        raise ValueError("thinking_budget must be an integer >= 0 or None: %r" % (tb,))
    return int(tb)


def _orcamento_da_sequencia(prompt, tokenizador, formato: str) -> OrcamentoRaciocinio | None:
    """Resolve o ID estrutural na admissão, nunca na thread HTTP que consome as respostas."""
    limite = prompt.thinking_budget
    if limite is None or prompt.cru:
        return None
    if formato == 'glimmer':
        from ...tokenizer_glimmer15 import ID_EOM
        return OrcamentoRaciocinio(limite, ID_EOM, glimmer=tokenizador.decodificar, prefixo=prompt.preparo.prefix)
    if not prompt.raciocinio:
        return None
    if formato == 'mistral':
        from .tokenizador_tekken import ID_FIM_PENSAR
        fechamento = ID_FIM_PENSAR
    else:
        ids = tokenizador.ids_texto(THINKING_END)
        if len(ids) != 1 or tokenizador.decodificar(ids) != THINKING_END:
            raise ValueError('thinking_budget requires a single closing token in the Qwen tokenizer')
        fechamento = ids[0]
    if fechamento in tokenizador.eos:
        raise ValueError('reasoning end token must not be an EOS token')
    return OrcamentoRaciocinio(limite, fechamento)


def mensagens_chatml(pedido: dict) -> list[dict]:
    """Converte sistema e mensagens do contrato para as mensagens que o chat template do checkpoint consome.

    @param pedido dict do contrato (`system` opcional e `messages` com `role`, `content` em texto ou em partes de
           texto e imagem, `thinking` e `tool_calls` no assistente e `tool_call_id` nas mensagens `tool`).
    @return list[dict] [{"role", "content"}], com a mensagem de sistema do topo primeiro quando houver e mensagens
            `system` tardias mantidas na sua posição cronológica exata; o conteúdo em partes vira a lista de itens do
            template (`_conteudo_template`); o assistente com `thinking` preenchido leva `reasoning_content` (respeitando
            `preserve_thinking=False` antes do último `user`, sem mutar os dicionários de entrada); o assistente com
            chamadas leva `tool_calls` ([{"id", "type": "function", "function": {"name", "arguments": dict}}]) e a
            mensagem `tool` leva `tool_call_id`.
    @throws ValueError papel fora de `ROLES`, conteúdo que não é texto nem partes válidas, `thinking` fora de `str`,
            imagem fora de `user` e `tool`, lista vazia ou histórico de ferramentas inválido (`validate_history`).
    @llmdoc O template é o do `tokenizer_config.json`; o servidor não inventa marcadores de papel. O template lê
            `tool_call.function.name` e percorre `arguments|items`, por isso os argumentos vão como mapeamento novo.
    """
    mensagens = pedido.get("messages")
    if not isinstance(mensagens, list) or not mensagens:
        raise ValueError("request without messages")
    preservar_raciocinio = _ler_preservar_raciocinio(pedido.get("template_variables"))
    saida = []
    sistema = pedido.get("system") or ""
    if not isinstance(sistema, str):
        raise ValueError("sistema must be a string")
    if sistema:
        saida.append({"role": "system", "content": sistema})
    for mensagem in mensagens:
        papel = mensagem.get("role")
        if papel not in ROLES:
            raise ValueError("invalid message: role %r" % (papel,))
        _conteudo_template(papel, mensagem.get("content"))
        raciocinio = mensagem.get("thinking")
        if raciocinio is not None and not isinstance(raciocinio, str):
            raise ValueError("invalid message: thinking must be a string, got %s" % type(raciocinio).__name__)
    validate_history(mensagens)
    ultimo_usuario = next((i for i in range(len(mensagens) - 1, -1, -1) if mensagens[i]["role"] == "user"), 0)
    for indice, mensagem in enumerate(mensagens):
        papel = mensagem["role"]
        convertida = {"role": papel, "content": _conteudo_template(papel, mensagem["content"])}
        raciocinio = mensagem.get("thinking")
        if papel == "assistant" and raciocinio and (preservar_raciocinio or indice >= ultimo_usuario):
            convertida["reasoning_content"] = raciocinio
        if mensagem.get("tool_calls"):
            convertida["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": dict(c["arguments"]) if isinstance(c.get("arguments"), dict) else c["arguments"],
                    },
                }
                for c in mensagem["tool_calls"]
            ]
        if papel == "tool":
            convertida["tool_call_id"] = mensagem["tool_call_id"]
        saida.append(convertida)
    return saida


def variaveis_da_geracao(variaveis_template: dict | None, preparo: PreparedTools,
                         orcamento_raciocinio: int | None = None) -> dict | None:
    """Variáveis do template para um prompt, com o raciocínio desligado na chamada forçada ou em orçamento zero.

    @param variaveis_template preferências do pedido (`template_variables`), ou None.
    @param preparo ferramentas validadas do pedido.
    @param orcamento_raciocinio `thinking_budget` já validado (`0` fecha o raciocínio já no prompt), ou None.
    @return dict | None as preferências filtradas (sem `preserve_thinking`, já aplicado em `mensagens_chatml`) com
            `enable_thinking` falso quando há prefixo forçado ou `orcamento_raciocinio == 0`; None sem preferências.
    @throws ValueError quando `preserve_thinking` presente em `variaveis_template` não é booleano.
    @llmdoc Ponto único da regra, usado por `generate` e por `count_tokens`, para a contagem medir o mesmo prompt da
            geração.
    """
    _ler_preservar_raciocinio(variaveis_template)
    variaveis = dict(variaveis_template or {})
    variaveis.pop("preserve_thinking", None)
    if preparo.prefix or orcamento_raciocinio == 0:
        variaveis["enable_thinking"] = False
    return variaveis or None


def sistema_tardio_como_usuario(mensagens: list[dict]) -> list[dict]:
    """Troca as mensagens de sistema do meio da conversa por mensagens do usuário marcadas como aviso do sistema.

    @param mensagens lista do template ({"role", "content"}).
    @return list[dict] lista nova; a mensagem de sistema do começo e as demais ficam como estão.
    @throws ValueError conversa sem nenhuma mensagem do usuário: um aviso do sistema não substitui a pergunta.
    @llmdoc Para o template que só aceita sistema no começo. A mensagem fica na posição em que veio, então o prompt até
            ela é o mesmo entre os turnos e o prefixo guardado continua valendo.
    """
    if not any(m["role"] == "user" for m in mensagens):
        raise ValueError("no user message found: a system message in the middle of the conversation cannot replace it")
    return [{**m, "role": "user", "content": "<system-reminder>\n%s\n</system-reminder>" % m["content"]}
            if indice and m["role"] == "system" else m for indice, m in enumerate(mensagens)]


class VariaveisTemplate:
    """Variáveis do template do servidor e as de cada requisição, iguais nos dois tokenizadores do checkpoint.

    @llmdoc Quem herda preenche `variaveis` com os padrões do servidor, já validados.
    """

    variaveis: dict

    def _variaveis_efetivas(self, variaveis_template: dict | None) -> dict:
        """Variáveis do template valendo para uma requisição: as do servidor com as preferências do pedido por cima.

        @param variaveis_template preferências validadas para esta requisição, ou None para manter os padrões.
        @return dict variáveis passadas ao template.
        @llmdoc Desligar descarta o esforço só no pedido atual; pedir esforço implica raciocínio ligado mesmo se a
                configuração do servidor estiver desligada.
        """
        variaveis = dict(self.variaveis)
        if variaveis_template:
            variaveis |= variaveis_template
            if variaveis_template.get("enable_thinking") is False:
                variaveis.pop("reasoning_effort", None)
            elif "reasoning_effort" in variaveis_template and variaveis.get("enable_thinking") is False:
                variaveis["enable_thinking"] = True
        return variaveis

    def raciocinio_ligado(self, variaveis_template: dict | None) -> bool:
        """Diz se o prompt desta requisição abre o raciocínio (`<think>`, ou `[THINK]` no Tekken).

        @param variaveis_template preferências validadas para esta requisição, ou None.
        @return bool falso só quando `enable_thinking` efetivo é falso (o template fecha o bloco vazio).
        @llmdoc Regra do `add_generation_prompt` do template: `enable_thinking` ausente ou verdadeiro abre o bloco.
        """
        return self._variaveis_efetivas(variaveis_template).get("enable_thinking") is not False


class _ProtecaoTokensEspeciais:
    """Proteção anti-injeção de tokens adicionados/especiais na renderização Jinja do `TokenizadorCheckpoint`.

    @llmdoc Lê todos os `added_tokens` do `tokenizer.json` do checkpoint (incluindo `<|im_end|>`, `<|im_start|>`,
            `<|endoftext|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
            `</tool_response>`, `<|vision_start|>`, `<|image_pad|>`, `<|video_pad|>`, etc.) e constrói uma instância BPE
            pura com todas as entradas de `added_tokens` neutralizadas por marcadores únicos de 128 bits (preservando os
            IDs do vocabulário). Quando dados de `messages` ou `tools` contêm algum desses literais (ou há imagens a
            expandir), substitui os literais nos dados por códigos de escape efêmeros antes do template Jinja: assim os
            únicos tokens adicionados presentes na string renderizada são os estruturais emitidos pelo próprio template
            ou por `prefixo_resposta`, enquanto os trechos de dados restaurados são tokenizados inteiros pela BPE pura,
            preservando fusões BPE de borda e estabilidade de prefixo LCP entre turnos.
    """

    def __init__(self, pasta_pesos: str) -> None:
        """Carrega `tokenizer.json` e prepara o mapa de tokens adicionados e o cache BPE puro.

        @param pasta_pesos pasta do checkpoint contendo `tokenizer.json`.
        @return None
        @throws FileNotFoundError `tokenizer.json` ausente; ImportError pacote `tokenizers` ausente.
        @llmdoc Mantém o caminho rápido intacto quando não há literais especiais nem imagens.
        """
        from tokenizers import Tokenizer

        caminho = Path(pasta_pesos) / "tokenizer.json"
        if not caminho.is_file():
            caminho = _caminho_leitura_local(pasta_pesos) / "tokenizer.json"
        if not caminho.is_file():
            raise FileNotFoundError("tokenizer.json missing: %s" % caminho)
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        adicionados = dados.get("added_tokens") or []
        mapa: dict[str, int] = {}
        codigo = secrets.token_hex(16)
        for token in adicionados:
            if isinstance(token, dict) and token.get("content"):
                conteudo = str(token["content"])
                ident = int(token["id"])
                mapa[conteudo] = ident
                token["content"] = "<|mk395-sem-uso-%d-%s|>" % (ident, codigo)
        self.mapa_especiais = mapa
        self.especiais_ordenados = tuple(sorted(mapa, key=len, reverse=True))
        # O Jinja termina a chave de <parameter=...> com '>'. Essa fronteira também
        # pode completar um especial; só o texto de dados é escapado, nunca a sintaxe.
        parciais = tuple(t[:-1] for t in self.especiais_ordenados if len(t) > 1 and t.endswith('>'))
        self.literais_dados = self.especiais_ordenados + parciais
        if self.especiais_ordenados:
            alternativas = "|".join(re.escape(t) for t in self.especiais_ordenados)
            sufixos = '|'.join(re.escape(t) for t in parciais)
            self.re_busca: re.Pattern[str] | None = re.compile(
                alternativas + (rf'|(?:{sufixos})\Z' if sufixos else ''))
            self.re_dividir: re.Pattern[str] | None = re.compile("(" + alternativas + ")")
        else:
            self.re_busca = None
            self.re_dividir = None
        tok_puro = Tokenizer.from_str(json.dumps(dados, ensure_ascii=False))
        self.cache_puro = CacheTrechos(lambda trecho: tok_puro.encode(trecho, add_special_tokens=False).ids)

    def contem_especial(self, valor: object) -> bool:
        """Diz se algum texto em `valor` contém literal de `added_tokens`.

        @param valor estrutura aninhada de mensagens ou ferramentas.
        @return bool verdadeiro quando há ao menos uma ocorrência literal de token adicionado.
        @llmdoc Varre textos recursivamente em C via `re_busca.search`.
        """
        if self.re_busca is None or valor is None:
            return False
        if isinstance(valor, str):
            return self.re_busca.search(valor) is not None
        if isinstance(valor, dict):
            return any(self.contem_especial(k) or self.contem_especial(v) for k, v in valor.items())
        if isinstance(valor, (list, tuple)):
            return any(self.contem_especial(item) for item in valor)
        return False

    def escapar_dados(self, valor: object, escapes: dict[str, str]) -> object:
        """Copia `valor` trocando cada ocorrência literal de token adicionado pelo seu código de escape.

        @param valor dado arbitrário (texto, lista, tupla, dicionário ou objeto opaco como `ImagemPreparada`).
        @param escapes mapa `token_especial -> codigo_escape`.
        @return object cópia com textos escapados em uma única passagem regex, sem mutar a entrada.
        @llmdoc Preserva objetos não textuais (`ImagemPreparada`, números, booleanos, `None`) por referência.
        """
        if self.re_busca is None or valor is None:
            return valor
        if isinstance(valor, str):
            return self.re_busca.sub(lambda m: escapes[m.group(0)], valor)
        if isinstance(valor, dict):
            return {self.escapar_dados(k, escapes): self.escapar_dados(v, escapes) for k, v in valor.items()}
        if isinstance(valor, list):
            return [self.escapar_dados(item, escapes) for item in valor]
        if isinstance(valor, tuple):
            return tuple(self.escapar_dados(item, escapes) for item in valor)
        return valor

    def escapar_mensagens(self, mensagens: list[dict], escapes: dict[str, str]) -> list[dict]:
        """Copia a lista de mensagens escapando apenas campos de dados e preservando chaves/papéis do envelope.

        @param mensagens lista de mensagens do formato ChatML.
        @param escapes mapa `token_especial -> codigo_escape`.
        @return list[dict] nova lista de mensagens pronta para marcação de imagens e renderização Jinja.
        @llmdoc Nunca altera `role` nem discriminadores `type` dos itens de conteúdo ou de `tool_calls`.
        """
        saida: list[dict] = []
        for mensagem in mensagens:
            nova = dict(mensagem)
            conteudo = mensagem.get("content")
            if isinstance(conteudo, str):
                nova["content"] = self.escapar_dados(conteudo, escapes)
            elif isinstance(conteudo, list):
                itens = []
                for item in conteudo:
                    if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                        itens.append({**item, "text": self.escapar_dados(item["text"], escapes)})
                    else:
                        itens.append(item)
                nova["content"] = itens
            if isinstance(mensagem.get("reasoning_content"), str):
                nova["reasoning_content"] = self.escapar_dados(mensagem["reasoning_content"], escapes)
            if isinstance(mensagem.get("tool_call_id"), str):
                nova["tool_call_id"] = self.escapar_dados(mensagem["tool_call_id"], escapes)
            if isinstance(mensagem.get("name"), str):
                nova["name"] = self.escapar_dados(mensagem["name"], escapes)
            if mensagem.get("tool_calls"):
                chamadas = []
                for chamada in mensagem["tool_calls"]:
                    funcao = chamada.get("function") or {}
                    chamadas.append({
                        **chamada,
                        "id": self.escapar_dados(chamada.get("id"), escapes),
                        "function": {
                            **funcao,
                            "name": self.escapar_dados(funcao.get("name"), escapes),
                            "arguments": self.escapar_dados(funcao.get("arguments"), escapes),
                        },
                    })
                nova["tool_calls"] = chamadas
            saida.append(nova)
        return saida

    @staticmethod
    def marcar_imagens_apos(mensagens: list[dict], marca: Callable[[int], str]) -> tuple[list[dict], list[ImagemPreparada]]:
        """Substitui cada item `image` por `{"type": "image"}` seguido imediatamente do texto marcador.

        @param mensagens mensagens do template (`content` texto ou lista de itens `text`/`image`).
        @param marca função `indice_imagem -> marcador`.
        @return tuple[list[dict], list[ImagemPreparada]] mensagens marcadas e imagens na ordem dos marcadores.
        @throws ValueError item `image` sem `ImagemPreparada`.
        @llmdoc Coloca o marcador logo após `{"type": "image"}` (colado a `<|vision_end|>`) para preservar prefixos
                emitidos pelo template antes de `<|vision_start|>`, como `Picture 1: ` com `add_vision_id=True`.
        """
        imagens: list[ImagemPreparada] = []
        saida: list[dict] = []
        for mensagem in mensagens:
            conteudo = mensagem.get("content")
            if not isinstance(conteudo, list):
                saida.append(mensagem)
                continue
            itens = []
            for item in conteudo:
                if isinstance(item, dict) and item.get("type") == "image":
                    imagem = item.get("imagem")
                    if not isinstance(imagem, ImagemPreparada):
                        raise ValueError("image item without ImagemPreparada")
                    itens.append({"type": "image"})
                    itens.append({"type": "text", "text": marca(len(imagens))})
                    imagens.append(imagem)
                else:
                    itens.append(item)
            saida.append({**mensagem, "content": itens})
        return saida, imagens

    def montar_prompt_protegido(
        self,
        mensagens: list[dict],
        renderizar: Callable[[list[dict], list | None], str],
        codificar_rapido: Callable[[str], list[int]],
        obter_ids_visao: Callable[[], IdsVisao],
        ferramentas: list | None = None,
        prefixo_resposta: str = "",
    ) -> PromptTokenizado:
        """Renderiza e tokeniza a conversa protegendo contra injeção de qualquer token adicionado literal.

        @param mensagens mensagens do template já adaptadas para sistema tardio.
        @param renderizar função `(mensagens, ferramentas) -> str` do template Jinja com `add_generation_prompt`.
        @param codificar_rapido codificador rápido com cache por mensagem para o caso comum sem especiais nem imagens.
        @param obter_ids_visao leitor tardio de `IdsVisao` do checkpoint.
        @param ferramentas lista `tools` do template, ou None.
        @param prefixo_resposta prefixo estrutural forçado após o prompt de geração.
        @return PromptTokenizado IDs tokenizados e posições `ImagemNoPrompt` das imagens anexadas.
        @throws ValueError template que não emitiu exatamente um placeholder por imagem ou deixou marcador residual.
        @llmdoc Sem imagens e sem literais de `added_tokens` em `mensagens` ou `ferramentas`, usa `codificar_rapido`
                sem sobrecusto. Caso contrário, escapa literais com nonce de 128 bits antes do Jinja, divide nos
                placeholders reais de imagem e nos tokens estruturais emitidos pelo template e tokeniza os trechos de
                dados restaurados inteiros em `cache_puro` (BPE pura, zero injeção de `<|im_end|>` ou outros especiais).
        """
        tem_lista = any(isinstance(m.get("content"), list) for m in mensagens)
        if tem_lista:
            # O template concatena textos adjacentes sem separador. Procurar especiais
            # sobre a mesma unidade, preservando a posição de cada mídia.
            normalizadas = []
            for mensagem in mensagens:
                conteudo = mensagem.get('content')
                if isinstance(conteudo, list):
                    partes = []
                    for texto, grupo in itertools.groupby(conteudo, lambda x: isinstance(x, dict) and x.get('type') == 'text'):
                        if texto:
                            partes.append({'type': 'text', 'text': ''.join(x['text'] for x in grupo)})
                        else:
                            partes.extend(grupo)
                    mensagem = {**mensagem, 'content': partes}
                normalizadas.append(mensagem)
            mensagens = normalizadas
        imagens_previas = self.marcar_imagens_apos(mensagens, lambda _i: "")[1] if tem_lista else []
        if not imagens_previas and not self.contem_especial(mensagens) and not self.contem_especial(ferramentas):
            return PromptTokenizado(codificar_rapido(renderizar(mensagens, ferramentas) + prefixo_resposta))

        nonce = "mk" + secrets.token_hex(16)
        escapes = {tok: "%se%dz" % (nonce, idx) for idx, tok in enumerate(self.literais_dados)}
        reverso = {cod: tok for tok, cod in escapes.items()}
        re_reverso = re.compile("%se\\d+z" % nonce)

        msgs_escapadas = self.escapar_mensagens(mensagens, escapes)
        ferr_escapadas = self.escapar_dados(ferramentas, escapes) if ferramentas else ferramentas
        marcadas, imagens = self.marcar_imagens_apos(msgs_escapadas, lambda idx: "%si%dz" % (nonce, idx))
        texto = renderizar(marcadas, ferr_escapadas) + prefixo_resposta

        cortes = re.split("%s%si(\\d+)z" % (re.escape(TRIO_IMAGEM), nonce), texto)
        trechos, ordem = cortes[0::2], [int(indice) for indice in cortes[1::2]]
        if sorted(ordem) != list(range(len(imagens))):
            raise ValueError("chat template emitted image placeholders %r for %d images" % (ordem, len(imagens)))
        visao_ids = obter_ids_visao() if imagens else None

        ids: list[int] = []
        no_prompt: list[ImagemNoPrompt] = []
        for posicao, trecho in enumerate(trechos):
            partes = self.re_dividir.split(trecho) if self.re_dividir is not None else [trecho]
            for parte in partes:
                if not parte:
                    continue
                id_especial = self.mapa_especiais.get(parte)
                if id_especial is not None:
                    ids.append(id_especial)
                else:
                    restaurada = re_reverso.sub(lambda m: reverso[m.group(0)], parte) if escapes else parte
                    if nonce in restaurada:
                        raise ValueError("chat template left an image marker or escape code outside an image placeholder")
                    ids.extend(self.cache_puro.ids(restaurada))
            if posicao < len(ordem):
                assert visao_ids is not None
                imagem = imagens[ordem[posicao]]
                ids.append(visao_ids.inicio)
                no_prompt.append(ImagemNoPrompt(imagem, len(ids)))
                ids.extend([visao_ids.imagem] * imagem.tokens)
                ids.append(visao_ids.fim)
        return PromptTokenizado(ids, tuple(no_prompt))


class TokenizadorCheckpoint(VariaveisTemplate):
    """Tokenizador e chat template reais do checkpoint, pelas funções de `napkin.server.serve_395`.

    @llmdoc Precisa dos pacotes `tokenizers` e `jinja2` (presentes no Python do Windows da bancada). O import é
            tardio: o módulo carrega sem eles e os testes injetam um tokenizador falso.
    """

    def __init__(self, pasta_pesos: str, variaveis_template: dict | None = None):
        """Abre `tokenizer.json`, lê os EOS do `generation_config.json` e guarda as variáveis do template.

        @param pasta_pesos pasta do checkpoint (tokenizer.json, tokenizer_config.json, generation_config.json).
        @param variaveis_template variáveis do template (`enable_thinking`, `reasoning_effort`); None = nenhuma,
               e o template usa os padrões dele (pensa, no nível padrão do modelo).
        @return None
        @throws FileNotFoundError arquivos do checkpoint ausentes; ValueError EOS ausente ou variável desconhecida;
                ImportError `tokenizers` ou `jinja2` ausentes.
        @llmdoc Os tokens de visão não são exigidos aqui (`ids_visao`, tardio): o checkpoint só de texto sobe.
        """
        from napkin.server import serve_395

        self._serve = serve_395
        self.pasta_pesos = pasta_pesos
        variaveis = dict(variaveis_template or {})
        self._sistema_tardio: bool | None = None
        self.variaveis = serve_395.variaveis_template(variaveis.pop("enable_thinking", None),
                                                      variaveis.pop("reasoning_effort", None))
        if variaveis:
            raise ValueError("unknown template variables: %s" % ", ".join(sorted(variaveis)))
        self._tokenizador = serve_395.carregar_tokenizador(pasta_pesos)
        self._codificar = CodificadorMensagens(self._tokenizador)
        self._protecao_especiais = _ProtecaoTokensEspeciais(pasta_pesos)
        self._ids_visao: IdsVisao | None = None
        self._tamanho_vocabulario: int | None = None
        self.eos = serve_395.ids_eos(pasta_pesos)

    def ids_visao(self) -> IdsVisao:
        """IDs dos tokens de visão do checkpoint, lidos na primeira imagem.

        @return IdsVisao
        @throws ValueError tokenizador do checkpoint sem algum dos três tokens (`ids_visao_do_tokenizador`).
        @llmdoc Tardio: o checkpoint só de texto (sem `<|image_pad|>` no `tokenizer.json`) sobe e serve texto; a falta
                dos tokens só aparece, alta, quando chega uma imagem, que o perfil sem visão já recusa antes
                (`MotorReal._exigir_visao`).
        """
        if self._ids_visao is None:
            self._ids_visao = ids_visao_do_tokenizador(self._tokenizador)
        return self._ids_visao

    def preparar_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                        ferramentas: list | None = None, prefixo_resposta: str = "") -> PromptTokenizado:
        """IDs do prompt com as imagens expandidas e proteção anti-injeção de tokens adicionados literais.

        @param mensagens lista do template ({"role", "content"}, `reasoning_content`, `tool_calls` e `tool_call_id`;
               o conteúdo pode ser a lista de itens de `_conteudo_template`).
        @param variaveis_template preferências validadas para esta requisição, ou None para manter os padrões.
        @param ferramentas lista `tools` do template, ou None sem ferramentas.
        @param prefixo_resposta texto acrescentado depois do prompt de geração (começo forçado da resposta).
        @return PromptTokenizado IDs (lista nova a cada chamada), imagens com início e posição M-RoPE e o
                deslocamento do RoPE.
        @throws ValueError exceção levantada pelo template ou template que não emitiu um trio por imagem.
        @llmdoc Sem imagens e sem literais de `added_tokens` escritos nos dados, usa `CodificadorMensagens` direto;
                com imagens ou literais como `<|im_end|>`, `<think>`, `<tool_call>` ou `<|image_pad|>` nos textos de
                usuário/assistente/ferramentas, protege os dados por escape com nonce e tokeniza-os em BPE pura para
                impedir falsificação de fronteiras ChatML, preservando 100% dos tokens estruturais reais do template,
                expansão de imagens (inclusive `add_vision_id=True`) e estabilidade de prefixo LCP.
        """
        variaveis = self._variaveis_efetivas(variaveis_template)
        if any(m["role"] == "system" for m in mensagens[1:]) and not self._aceita_sistema_tardio():
            mensagens = sistema_tardio_como_usuario(mensagens)

        def renderizar(mensagens_template: list[dict], ferramentas_template: list | None) -> str:
            """Texto do template para as mensagens e ferramentas dadas, com as variáveis desta requisição.

            @param mensagens_template mensagens do template.
            @param ferramentas_template lista `tools`, ou None.
            @return str texto renderizado com o prompt de geração.
            @llmdoc `tools` só entra com ferramentas, porque o template muda o bloco de sistema com qualquer lista.
            """
            extras = dict(variaveis)
            if ferramentas_template:
                extras["tools"] = ferramentas_template
            return self._serve.montar_prompt(self.pasta_pesos, mensagens_template, **extras)

        return self._protecao_especiais.montar_prompt_protegido(
            mensagens, renderizar, self._codificar, self.ids_visao, ferramentas, prefixo_resposta
        )

    def _aceita_sistema_tardio(self) -> bool:
        """Diz se o template aceita mensagem de sistema no meio da conversa.

        @return bool verdadeiro no Qwen4-35B-A3B; falso no Qwen3.8-Flash-Next, cujo template a recusa.
        @throws ValueError template que não renderiza nem uma conversa simples.
        @llmdoc Renderiza uma conversa mínima na primeira vez e guarda a resposta.
        """
        if self._sistema_tardio is None:
            conversa = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"},
                        {"role": "assistant", "content": "c"}]
            pergunta = {"role": "user", "content": "e"}
            self._serve.montar_prompt(self.pasta_pesos, [*conversa, pergunta])
            try:
                self._serve.montar_prompt(self.pasta_pesos, [*conversa, {"role": "system", "content": "d"}, pergunta])
                self._sistema_tardio = True
            except Exception:
                self._sistema_tardio = False
        return self._sistema_tardio

    def ids_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                   ferramentas: list | None = None, prefixo_resposta: str = "") -> list[int]:
        """IDs do prompt (os de `preparar_prompt`).

        @param mensagens lista do template ({"role", "content"}, `tool_calls` e `tool_call_id`).
        @param variaveis_template preferências validadas para esta requisição, ou None para manter os padrões.
        @param ferramentas lista `tools` do template, ou None sem ferramentas.
        @param prefixo_resposta texto acrescentado depois do prompt de geração (começo forçado da resposta).
        @return list[int] IDs do prompt (lista nova a cada chamada, de quem chama).
        @throws ValueError exceção levantada pelo template.
        @llmdoc Caminho do prompt sem imagens do `MotorReal` (e da contagem); o token de visão escrito no texto também
                sai como texto comum aqui.
        """
        return self.preparar_prompt(mensagens, variaveis_template=variaveis_template, ferramentas=ferramentas,
                                    prefixo_resposta=prefixo_resposta).ids

    def decodificar(self, ids: list[int]) -> str:
        """Texto dos IDs gerados, com os especiais escritos.

        @param ids IDs gerados (sem o EOS).
        @return str texto; pode terminar em U+FFFD quando um caractere multibyte ainda está incompleto.
        @llmdoc Igual ao `responder_IDs` do serve: decodifica o acumulado.
        """
        return self._tokenizador.decode(ids, skip_special_tokens=False)

    def decodificar_sem_especiais(self, ids: list[int]) -> str:
        """Texto dos IDs sem os tokens especiais.

        @param ids IDs do vocabulário.
        @return str texto; o especial não escreve nada.
        @llmdoc Só na conclusão crua (`TokenizadorCru`).
        """
        return self._tokenizador.decode(ids, skip_special_tokens=True)

    def ids_texto(self, texto: str) -> list[int]:
        """IDs de um texto cru, sem template e sem token acrescentado.

        @param texto prompt da conclusão crua.
        @return list[int] IDs; um especial escrito no texto vira o token dele.
        """
        return self._codificar(texto)

    def tamanho_vocabulario(self) -> int:
        """Menor inteiro acima de todos os IDs do tokenizador.

        @return int limite dos IDs aceitos num prompt em IDs.
        @llmdoc Lido na primeira conclusão crua e guardado: `get_vocab` monta o dicionário inteiro.
        """
        if self._tamanho_vocabulario is None:
            self._tamanho_vocabulario = max(self._tokenizador.get_vocab(with_added_tokens=True).values()) + 1
        return self._tamanho_vocabulario

    def texto_token(self, token_id: int) -> str:
        """Texto individual de um ID de token para eventos `logprobs` em rotas de chat.

        @param token_id ID inteiro devolvido pela cabeça do modelo.
        @return str texto UTF-8 do token (incluindo marcas especiais como `</think>` e `</tool_call>`, ou U+FFFD em
                byte UTF-8 parcial), string vazia nos IDs de parada `eos` ou `"<id:N>"` fora do vocabulário.
        @throws TypeError quando `token_id` não é `int` (ou é `bool`).
        @llmdoc Atende `condutor_lote.conduzir_sequencia` e permite que `translators.responses` recorte os logprobs do
                raciocínio e de chamadas de ferramenta pelas marcas especiais, sem expor `<|im_end|>` no EOS final.
        """
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token_id must be an int, got %r" % (token_id,))
        if token_id < 0 or token_id >= self.tamanho_vocabulario():
            return "<id:%d>" % token_id
        if token_id in self.eos:
            return ""
        return self.decodificar([token_id])


class TokenizadorTekkenCheckpoint(VariaveisTemplate):
    """Adaptador do `TokenizadorTekken` (Tekken v15 puro Python) para o contrato de tokenizador do `MotorReal`.

    @llmdoc Carrega `tekken.json` sem PyTorch nem `tokenizers`/`jinja2`. Expõe `eos = {ID_EOS}`,
            `formato_ferramentas = "mistral"`, `raciocinio_ligado`, `preparar_prompt`, `ids_prompt` e `decodificar`,
            com a mesma interface de `TokenizadorCheckpoint`.
    """

    formato_ferramentas = "mistral"

    def __init__(self, pasta_pesos: str, variaveis_template: dict | None = None):
        """Abre `tekken.json` e valida as variáveis de raciocínio do servidor.

        @param pasta_pesos pasta do checkpoint contendo `tekken.json`.
        @param variaveis_template preferências padrão (`enable_thinking`, `reasoning_effort`), ou None.
        @return None
        @throws FileNotFoundError `tekken.json` ausente; ValueError variáveis desconhecidas ou inválidas.
        """
        from .tokenizador_tekken import ID_EOS, TokenizadorTekken

        self.pasta_pesos = pasta_pesos
        variaveis = dict(variaveis_template or {})
        self.variaveis: dict = {}
        if "enable_thinking" in variaveis:
            val = variaveis.pop("enable_thinking")
            if val is not None:
                if not isinstance(val, bool):
                    raise ValueError(f"enable_thinking must be a boolean: {val!r}")
                self.variaveis["enable_thinking"] = val
        if "reasoning_effort" in variaveis:
            esf = variaveis.pop("reasoning_effort")
            if esf is not None:
                self.variaveis["reasoning_effort"] = esf
        if variaveis:
            raise ValueError("unknown template variables: %s" % ", ".join(sorted(variaveis)))
        self._tekken = TokenizadorTekken(Path(pasta_pesos) / "tekken.json")
        self.eos = {ID_EOS}

    def ids_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                   ferramentas: list | None = None, prefixo_resposta: str = "") -> list[int]:
        """Codifica a conversa em IDs Tekken v15 imunes a injeção de controle.

        @param mensagens lista do formato chat (`role`/`content`/`tool_calls`/`tool_call_id`).
        @param variaveis_template preferências da requisição, ou None.
        @param ferramentas lista `tools`, ou None.
        @param prefixo_resposta prefixo estrutural forçado (`"[TOOL_CALLS]"` ou `"[TOOL_CALLS]<nome>[ARGS]"`).
        @return list[int] sequência de IDs para o motor.
        """
        variaveis = self._variaveis_efetivas(variaveis_template)
        pensar = variaveis.get("enable_thinking") is not False
        esforco = variaveis.get("reasoning_effort") if pensar else None
        return self._tekken.codificar_conversa(
            mensagens,
            ferramentas=ferramentas,
            habilitar_pensamento=pensar,
            esforco_raciocinio=esforco,
            prefixo_forcado=prefixo_resposta,
        )

    def preparar_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                        ferramentas: list | None = None, prefixo_resposta: str = "") -> PromptTokenizado:
        """Retorna `PromptTokenizado` com os IDs Tekken v15 e as imagens Pixtral expandidas.

        @param mensagens lista do formato chat (podendo conter itens `{"type": "image", "imagem": ImagemPreparada}`).
        @param variaveis_template preferências da requisição, ou None.
        @param ferramentas lista `tools`, ou None.
        @param prefixo_resposta prefixo estrutural forçado.
        @return PromptTokenizado com `imagens` convertidas para formato `"pixtral"`.
        """
        variaveis = self._variaveis_efetivas(variaveis_template)
        pensar = variaveis.get("enable_thinking") is not False
        esforco = variaveis.get("reasoning_effort") if pensar else None
        ids, imagens = self._tekken.codificar_conversa_multimodal(
            mensagens,
            ferramentas=ferramentas,
            habilitar_pensamento=pensar,
            esforco_raciocinio=esforco,
            prefixo_forcado=prefixo_resposta,
            permitir_imagens=True,
        )
        return PromptTokenizado(ids=ids, imagens=tuple(imagens))

    def decodificar(self, ids: list[int]) -> str:
        """Decodifica IDs gerados mantendo tokens especiais (`[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`).

        @param ids IDs gerados (sem EOS).
        @return str texto UTF-8 acumulado.
        """
        return self._tekken.decode(ids, pular_especiais=False)

    def decodificar_sem_especiais(self, ids: list[int]) -> str:
        """Texto dos IDs sem os tokens especiais.

        @param ids IDs do vocabulário.
        @return str texto; o especial não escreve nada.
        @llmdoc Só na conclusão crua (`TokenizadorCru`).
        """
        return self._tekken.decode(ids, pular_especiais=True)

    def ids_texto(self, texto: str) -> list[int]:
        """IDs de um texto cru, sem template, com o `<s>` que o modelo espera no começo.

        @param texto prompt da conclusão crua.
        @return list[int] IDs; um especial escrito no texto vira o token dele, menos o `[IMG]`, que continua texto, e o
                `<s>` já escrito não se repete.
        """
        ids = self._tekken.encode(texto, reconhecer_especiais=True)
        return ids if ids[:1] == [self._tekken.bos_id] else [self._tekken.bos_id] + ids

    def tamanho_vocabulario(self) -> int:
        """Menor inteiro acima de todos os IDs do tokenizador.

        @return int limite dos IDs aceitos num prompt em IDs.
        @llmdoc Delega diretamente ao vocabulário Tekken carregado (`262.144`).
        """
        return self._tekken.tamanho_vocabulario

    def texto_token(self, token_id: int) -> str:
        """Texto individual de um ID de token Tekken v15 para eventos `logprobs`.

        @param token_id ID inteiro devolvido pela cabeça do modelo.
        @return str texto UTF-8 do token (incluindo marcas especiais como `[/THINK]` e `[TOOL_CALLS]`, ou U+FFFD em
                byte UTF-8 parcial), string vazia em `eos` (`</s>`) ou `"<id:N>"` fora do vocabulário.
        @throws TypeError quando `token_id` não é `int` (ou é `bool`).
        @llmdoc Mantém o mesmo contrato de `TokenizadorCheckpoint.texto_token` para `conduzir_sequencia`.
        """
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token_id must be an int, got %r" % (token_id,))
        if token_id < 0 or token_id >= self.tamanho_vocabulario():
            return "<id:%d>" % token_id
        if token_id in self.eos:
            return ""
        return self.decodificar([token_id])


class TokenizadorGlimmer15Checkpoint(VariaveisTemplate):
    """Adaptador do `TokenizadorGlimmer15` (ByteLevel BPE 202.048 puro Python) para o contrato de `MotorReal`.

    @llmdoc Carrega `tokenizer.json` do Muse Glimmer 1.5 sem PyTorch nem `transformers`, expondo
            `eos = set(TOKENS_PARADA_GLIMMER15)`, `ids_prompt`, `preparar_prompt`, `decodificar`,
            `decodificar_sem_especiais`, `ids_texto` e `tamanho_vocabulario`.
    """

    formato_ferramentas = "glimmer"

    def __init__(self, pasta_pesos: str, variaveis_template: dict | None = None):
        """Abre `tokenizer.json` do Muse Glimmer 1.5 e valida as variáveis de raciocínio."""
        from ...tokenizer_glimmer15 import ID_BOS, TOKENS_PARADA_GLIMMER15, TokenizadorGlimmer15

        self.pasta_pesos = pasta_pesos
        variaveis = dict(variaveis_template or {})
        self.variaveis: dict = {}
        if "enable_thinking" in variaveis:
            val = variaveis.pop("enable_thinking")
            if val is not None:
                if not isinstance(val, bool):
                    raise ValueError(f"enable_thinking must be a boolean: {val!r}")
                self.variaveis["enable_thinking"] = val
        if "reasoning_effort" in variaveis:
            esf = variaveis.pop("reasoning_effort")
            if esf is not None:
                self.variaveis["reasoning_effort"] = esf
        if variaveis:
            raise ValueError("unknown template variables: %s" % ", ".join(sorted(variaveis)))
        self._g15 = TokenizadorGlimmer15(Path(pasta_pesos))
        self._bos_id = ID_BOS
        self.eos = set(TOKENS_PARADA_GLIMMER15)

    def ids_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                   ferramentas: list | None = None, prefixo_resposta: str = "") -> list[int]:
        """Codifica a conversa em IDs Muse Glimmer 1.5 imunes a injeção de controle."""
        variaveis = self._variaveis_efetivas(variaveis_template)
        pensar = variaveis.get("enable_thinking") is not False
        esforco = str(variaveis.get("reasoning_effort") or ("xhigh" if pensar else "low"))
        ids = self._g15.codificar_conversa(
            mensagens,
            ferramentas=ferramentas,
            adicionar_prompt_geracao=True,
            esforco_raciocinio=esforco,
        )
        if prefixo_resposta:
            ids.extend(self._g15.codificar(prefixo_resposta, adicionar_bos=False, reconhecer_especiais=True))
        return ids

    def preparar_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                        ferramentas: list | None = None, prefixo_resposta: str = "") -> PromptTokenizado:
        """Retorna `PromptTokenizado` com os IDs Muse Glimmer 1.5 e slots multimodais `<|patch|>`."""
        from ...tokenizer_glimmer15 import ID_IMAGE_END, ID_IMAGE_START, ID_PATCH

        imagens_extraidas: list[ImagemPreparada] = []
        tokens_midia: list[int] = []
        for msg in mensagens:
            conteudo = msg.get("content")
            if isinstance(conteudo, list):
                for item in conteudo:
                    if isinstance(item, dict) and item.get("type") == "image" and isinstance(item.get("imagem"), ImagemPreparada):
                        img: ImagemPreparada = item["imagem"]
                        imagens_extraidas.append(img)
                        tokens_midia.append(img.tokens)
        variaveis = self._variaveis_efetivas(variaveis_template)
        pensar = variaveis.get("enable_thinking") is not False
        esforco = str(variaveis.get("reasoning_effort") or ("xhigh" if pensar else "low"))
        ids = self._g15.codificar_conversa(
            mensagens,
            ferramentas=ferramentas,
            adicionar_prompt_geracao=True,
            esforco_raciocinio=esforco,
            tokens_por_midia=tokens_midia if tokens_midia else None,
        )
        if prefixo_resposta:
            ids.extend(self._g15.codificar(prefixo_resposta, adicionar_bos=False, reconhecer_especiais=True))
        posicoes_img = []
        cursor = 0
        for idx_img, img in enumerate(imagens_extraidas):
            qtd = img.tokens
            encontrou = False
            while cursor <= len(ids) - qtd:
                tem_delim = (
                    cursor > 0
                    and cursor + qtd < len(ids)
                    and ids[cursor - 1] == ID_IMAGE_START
                    and ids[cursor + qtd] == ID_IMAGE_END
                )
                if tem_delim and ids[cursor] == ID_PATCH and all(t == ID_PATCH for t in ids[cursor:cursor + qtd]):
                    posicoes_img.append(ImagemNoPrompt(imagem=img, inicio=cursor))
                    cursor += qtd + 1
                    encontrou = True
                    break
                cursor += 1
            if not encontrou:
                raise ValueError(
                    f"image {idx_img} ({qtd} <|patch|> tokens) not found in tokenized Muse Glimmer 1.5 prompt"
                )
        return PromptTokenizado(ids=ids, imagens=tuple(posicoes_img))

    def decodificar(self, ids: list[int]) -> str:
        """Decodifica IDs gerados."""
        return self._g15.decodificar(ids, pular_especiais=False)

    def decodificar_sem_especiais(self, ids: list[int]) -> str:
        """Decodifica IDs omitindo tokens especiais."""
        return self._g15.decodificar(ids, pular_especiais=True)

    def ids_texto(self, texto: str) -> list[int]:
        """Codifica texto cru com `<|begin_of_text|>` inicial, reconhecendo especiais exceto placeholders de mídia."""
        from ...tokenizer_glimmer15 import ID_PATCH, ID_VIDEO

        ids = self._g15.codificar(
            texto,
            adicionar_bos=False,
            reconhecer_especiais=True,
            ignorar_especiais=(ID_PATCH, ID_VIDEO),
        )
        return ids if ids[:1] == [self._bos_id] else [self._bos_id] + ids

    def tamanho_vocabulario(self) -> int:
        """Tamanho total do vocabulário Muse Glimmer 1.5 (`202.048`).

        @return int limite superior exclusivo dos IDs do tokenizador.
        @llmdoc Delega diretamente a `TokenizadorGlimmer15.tamanho_vocabulario`.
        """
        return self._g15.tamanho_vocabulario

    def texto_token(self, token_id: int) -> str:
        """Texto individual de um ID de token Muse Glimmer 1.5 para eventos `logprobs`.

        @param token_id ID inteiro devolvido pela cabeça do modelo.
        @return str texto UTF-8 do token, string vazia nos tokens especiais (`200000..202047`) ou `"<id:N>"` fora do
                vocabulário.
        @throws TypeError quando `token_id` não é `int` (ou é `bool`).
        @llmdoc Delega diretamente para `TokenizadorGlimmer15.texto_token`.
        """
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token_id must be an int, got %r" % (token_id,))
        return self._g15.texto_token(token_id)


class TokenizadorCru:
    """Vista do tokenizador do checkpoint para uma conclusão crua (`prompt` sem o template).

    @llmdoc O texto sai sem os tokens especiais, como nas outras APIs de conclusão: não há raciocínio nem chamada de
            ferramenta para interpretar. Tem o contrato que `conduzir_sequencia` usa (`decodificar`, `eos` e, com
            log-probabilidades, `texto_token`).
    """

    def __init__(self, tokenizador):
        """Guarda o tokenizador do checkpoint.

        @param tokenizador `TokenizadorCheckpoint` ou `TokenizadorTekkenCheckpoint`.
        @return None
        """
        self._base = tokenizador
        self.eos = tokenizador.eos

    def decodificar(self, ids: list[int]) -> str:
        """Texto dos IDs gerados, sem os especiais.

        @param ids IDs gerados.
        @return str texto; pode terminar em U+FFFD com um caractere multibyte incompleto.
        """
        return self._base.decodificar_sem_especiais(ids)

    def texto_token(self, token: int) -> str:
        """Texto de um token na resposta das log-probabilidades.

        @param token ID do vocabulário do modelo.
        @return str texto do token, vazio num especial, ou `<id:N>` num ID que o tokenizador não tem.
        @llmdoc O vocabulário dos logits é maior que o do tokenizador: o ID sem texto precisa de um nome próprio para
                não se confundir com os especiais.
        """
        if token < 0 or token >= self._base.tamanho_vocabulario():
            return "<id:%d>" % token
        return self._base.decodificar_sem_especiais([token])


ALINHAMENTO_SECAO = 64
"""Alinhamento, em bytes, do começo de cada imagem na seção de memória dos pixels."""


def deslocamentos_alinhados(tamanhos: list[int]) -> tuple[list[int], int]:
    """Deslocamento de cada parte numa seção contígua, alinhado a ALINHAMENTO_SECAO, e o tamanho total.

    @param tamanhos bytes de cada parte, na ordem.
    @return tuple (deslocamentos, tamanho total da seção).
    @throws ValueError lista vazia ou parte vazia.
    @llmdoc Comum ao transporte Win32 e ao transporte falso dos testes, para os deslocamentos da fonte
            `pixels <seção> <deslocamento> <bytes>` de cada linha `imagem` serem os mesmos nos dois.
    """
    if not tamanhos or any(tamanho < 1 for tamanho in tamanhos):
        raise ValueError("image section without parts or with an empty part: %r" % (tamanhos,))
    deslocamentos, atual = [], 0
    for tamanho in tamanhos:
        deslocamentos.append(atual)
        atual = (atual + tamanho + ALINHAMENTO_SECAO - 1) // ALINHAMENTO_SECAO * ALINHAMENTO_SECAO
    return deslocamentos, atual


class SecaoMemoria:
    """Seção de memória compartilhada com os pixels das imagens de uma requisição.

    @llmdoc `nome` e o deslocamento de cada imagem vão na fonte `pixels <seção> <deslocamento> <bytes>` da linha
            `imagem` dela, mandada depois do `entrou`; `fechar` solta o HANDLE do servidor (idempotente) no fim da
            requisição, depois de todas as linhas `imagem`. Criada por `criar_secao_memoria` do transporte.
    """

    def __init__(self, nome: str, deslocamentos: list[int], liberar: Callable[[], object]) -> None:
        """Guarda o nome, os deslocamentos e a função que solta o recurso.

        @param nome nome da seção.
        @param deslocamentos deslocamento de cada imagem.
        @param liberar função sem argumentos que fecha o HANDLE.
        @return None
        @llmdoc Sem E/S.
        """
        self.nome, self.deslocamentos, self._liberar = nome, list(deslocamentos), liberar

    def fechar(self) -> None:
        """Solta o HANDLE da seção uma vez.

        @return None
        @llmdoc Chamado no fim da requisição; a seção some quando nenhum processo a mantém aberta.
        """
        liberar, self._liberar = self._liberar, None
        if liberar is not None:
            liberar()


class TransporteWin32:
    """Transporte real: pipe nomeado do controle autenticado e pipes da troca, por `ctypes` no Windows.

    @llmdoc Porte da anexação de `rodada_residente.py::CanalControle` (processo None): confere PID e criação do
            servidor do pipe contra o registro antes de qualquer escrita, não cria processo, não altera ACL e não
            envia encerramento. Canal ocupado por outro cliente (a triagem) falha no prazo, sem insistir.
    """

    ERRO_ARQUIVO_AUSENTE, ERRO_TEMPO, ERRO_OCUPADO = 2, 121, 231
    ERROS_PIPE_FECHADO = (109, 233)  # ERROR_BROKEN_PIPE e ERROR_PIPE_NOT_CONNECTED
    PROCESSO_CONSULTA_LIMITADA, AINDA_ATIVO = 0x1000, 259

    def __init__(self):
        """Declara as assinaturas das APIs Win32 usadas.

        @return None
        @throws RuntimeError fora do Windows.
        @llmdoc HANDLE de 64 bits declarado explicitamente em todas as assinaturas.
        """
        if os.name != "nt":
            raise RuntimeError("TransporteWin32 requires the Windows Python")
        import ctypes
        from ctypes import wintypes

        self._ctypes, self._wintypes = ctypes, wintypes
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        contratos = {
            "WaitNamedPipeW": ([wintypes.LPCWSTR, wintypes.DWORD], wintypes.BOOL),
            "CreateFileW": ([wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                             wintypes.DWORD, wintypes.HANDLE], wintypes.HANDLE),
            "GetNamedPipeServerProcessId": ([wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG)], wintypes.BOOL),
            "GetExitCodeProcess": ([wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            "GetProcessTimes": ([wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4, wintypes.BOOL),
            "GetProcessId": ([wintypes.HANDLE], wintypes.DWORD),
            "OpenProcess": ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "PeekNamedPipe": ([wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                               ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            "CreateFileMappingW": ([wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.LPCWSTR], wintypes.HANDLE),
            "MapViewOfFile": ([wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t],
                              wintypes.LPVOID),
            "UnmapViewOfFile": ([wintypes.LPCVOID], wintypes.BOOL),
        }
        for nome, (argumentos, retorno) in contratos.items():
            funcao = getattr(api, nome)
            funcao.argtypes, funcao.restype = argumentos, retorno
        self._api = api

    def _falhar(self, operacao: str):
        """Propaga o último erro Win32.

        @param operacao API que acabou de falhar.
        @return nunca.
        @throws OSError com o código Win32 original.
        @llmdoc Chamar logo depois da falha, antes de outra chamada Win32.
        """
        codigo = self._ctypes.get_last_error()
        raise OSError(codigo, "%s failed (Win32=%d)" % (operacao, codigo))

    def _identidade(self, identificador) -> tuple[int, int]:
        """PID e FILETIME de criação de um processo pelo HANDLE.

        @param identificador HANDLE aberto com consulta limitada.
        @return tuple[int, int] PID e criação.
        @throws OSError consulta recusada.
        @llmdoc A criação distingue reaproveitamento de PID.
        """
        wt = self._wintypes
        pid = self._api.GetProcessId(identificador)
        if not pid:
            self._falhar("GetProcessId")
        tempos = [wt.FILETIME() for _ in range(4)]
        if not self._api.GetProcessTimes(identificador, *(self._ctypes.byref(t) for t in tempos)):
            self._falhar("GetProcessTimes")
        return pid, (tempos[0].dwHighDateTime << 32) | tempos[0].dwLowDateTime

    def abrir_controle(self, nome: str, identidade: dict, prazo: float):
        """Abre o pipe de controle do residente registrado e autentica o servidor antes de devolver.

        @param nome nome do controle sem o prefixo `\\\\.\\pipe\\`.
        @param identidade {"PID", "criacao_FILETIME"} do registro.
        @param prazo segundos máximos de espera pelo pipe livre.
        @return io.FileIO arquivo binário duplex sem buffer.
        @throws RuntimeError residente saiu, identidade divergente ou canal ocupado no prazo; OSError falha Win32.
        @llmdoc O HANDLE de consulta ao processo é aberto e fechado aqui; o canal devolvido é o único recurso vivo.
        """
        api, ct, wt = self._api, self._ctypes, self._wintypes
        esperado = (identidade["PID"], identidade["criacao_FILETIME"])
        processo = api.OpenProcess(self.PROCESSO_CONSULTA_LIMITADA, False, esperado[0])
        if not processo:
            self._falhar("OpenProcess of the registered resident")
        try:
            if self._identidade(processo) != esperado:
                raise RuntimeError("resident PID/creation time differ from the registry: the registry belongs to another load")
            caminho = "\\\\.\\pipe\\" + nome
            limite = time.monotonic() + prazo
            while True:
                codigo = wt.DWORD()
                if not api.GetExitCodeProcess(processo, ct.byref(codigo)):
                    self._falhar("GetExitCodeProcess of the resident")
                if codigo.value != self.AINDA_ATIVO:
                    raise RuntimeError("registered resident exited with code %s" % codigo.value)
                if time.monotonic() >= limite:
                    raise RuntimeError("resident channel busy or missing for %.0f s (another client, for "
                                       "example the triage, is connected)" % prazo)
                if not api.WaitNamedPipeW(caminho, 1):
                    erro = ct.get_last_error()
                    if erro not in (self.ERRO_ARQUIVO_AUSENTE, self.ERRO_TEMPO, self.ERRO_OCUPADO):
                        raise OSError(erro, "WaitNamedPipeW failed (Win32=%d)" % erro)
                    time.sleep(min(0.1, max(0.0, limite - time.monotonic())))
                    continue
                identificador = api.CreateFileW(caminho, 0xC0000000, 0, None, 3, 0, None)
                if identificador == ct.c_void_p(-1).value:
                    erro = ct.get_last_error()
                    if erro in (self.ERRO_ARQUIVO_AUSENTE, self.ERRO_OCUPADO):
                        continue
                    raise OSError(erro, "CreateFileW failed (Win32=%d)" % erro)
                try:
                    pid_servidor = wt.ULONG()
                    if not api.GetNamedPipeServerProcessId(identificador, ct.byref(pid_servidor)):
                        self._falhar("GetNamedPipeServerProcessId")
                    if pid_servidor.value != esperado[0]:
                        raise RuntimeError("control pipe server is not the registered resident")
                    if self._identidade(processo) != esperado:
                        raise RuntimeError("resident creation time changed during the connection")
                    import msvcrt

                    descritor = msvcrt.open_osfhandle(identificador, os.O_RDWR | os.O_BINARY)
                except BaseException:
                    api.CloseHandle(identificador)
                    raise
                return os.fdopen(descritor, "r+b", buffering=0)
        finally:
            if not api.CloseHandle(processo):
                self._falhar("CloseHandle of the resident")

    def abrir_pipes_troca(self, entrada: str, saida: str):
        """Conecta os dois pipes da troca na ordem em que o residente os aceita (entrada, depois saída).

        @param entrada nome completo do pipe da entrada do protocolo (o residente lê).
        @param saida nome completo do pipe da saída do protocolo (o residente escreve).
        @return tuple (arquivo binário de escrita sem buffer, arquivo binário de leitura com buffer).
        @throws OSError pipe recusado.
        @llmdoc os.open sem O_CREAT/O_TRUNC: a CRT abre com OPEN_EXISTING, a disposição válida para cliente de pipe.
                A escrita fica sem buffer (uma escrita por linha, sem flush esquecido). A leitura usa o BufferedReader
                padrão: o `readline` de um FileIO sem buffer lê um byte por ReadFile, e o pipe é de bytes e
                bloqueante, então o ReadFile com buffer devolve o que já chegou e o `readline` continua até a quebra
                de linha ou o EOF, como antes. Bytes além da quebra de linha, se viessem, ficariam no buffer em vez do
                pipe e sairiam no `readline` seguinte, na mesma ordem.
        """
        escrita = os.fdopen(os.open(entrada, os.O_WRONLY | os.O_BINARY), "wb", buffering=0)
        try:
            leitura = open(saida, "rb")
        except BaseException:
            escrita.close()
            raise
        return escrita, leitura

    def saida_disponivel(self, leitura) -> int | None:
        """Bytes esperando no pipe de saída da troca, sem ler nem bloquear.

        @param leitura arquivo de leitura devolvido por `abrir_pipes_troca`.
        @return int | None bytes prontos para ler (0 = nada ainda, pipe aberto); None = o residente fechou o pipe e
                não sobrou nada.
        @throws OSError PeekNamedPipe recusado por outro motivo.
        @llmdoc PeekNamedPipe no HANDLE do descritor (msvcrt.get_osfhandle). Base de `SessaoTroca.drenar_saida`, que
                só lê o que já chegou e por isso nunca fica preso num ReadFile.
        """
        import msvcrt

        disponivel = self._wintypes.DWORD(0)
        identificador = msvcrt.get_osfhandle(leitura.fileno())
        if self._api.PeekNamedPipe(identificador, None, 0, None, self._ctypes.byref(disponivel), None):
            return disponivel.value
        if self._ctypes.get_last_error() in self.ERROS_PIPE_FECHADO:
            return None
        self._falhar("PeekNamedPipe")

    PAGINA_LEITURA_ESCRITA, MAPA_ESCRITA = 0x04, 0x0002

    def criar_secao_memoria(self, nome: str, partes: list[bytes]) -> "SecaoMemoria":
        """Cria a seção nomeada de memória compartilhada com os pixels de uma requisição e copia as partes nela.

        @param nome nome da seção (`Local\\mk395-visao-<pid>-<n>`), o mesmo que vai na fonte
               `pixels <seção> <deslocamento> <bytes>` de cada linha `imagem`.
        @param partes bytes de cada imagem (`ImagemPreparada.bytes_bf16`), na ordem das imagens.
        @return SecaoMemoria com o nome, o deslocamento de cada parte e o HANDLE da seção (fechado por `fechar`).
        @throws OSError criação ou mapeamento recusado pelo Windows (inclusive nome já existente).
        @llmdoc Seção do arquivo de paginação (CreateFileMappingW com INVALID_HANDLE_VALUE), partes contíguas com
                deslocamentos múltiplos de 64; a vista de escrita é desfeita logo depois da cópia, e a seção vive
                enquanto o HANDLE do servidor (ou o do residente que a abriu) estiver aberto.
        """
        ct, wt = self._ctypes, self._wintypes
        deslocamentos, tamanho = deslocamentos_alinhados([len(parte) for parte in partes])
        identificador = self._api.CreateFileMappingW(wt.HANDLE(-1), None, self.PAGINA_LEITURA_ESCRITA,
                                                     (tamanho >> 32) & 0xFFFFFFFF, tamanho & 0xFFFFFFFF, nome)
        if not identificador:
            self._falhar("CreateFileMappingW")
        if ct.get_last_error() == 183:  # ERROR_ALREADY_EXISTS: a seção é de outro dono
            self._api.CloseHandle(identificador)
            raise OSError(183, "memory section %s already exists" % nome)
        try:
            vista = self._api.MapViewOfFile(identificador, self.MAPA_ESCRITA, 0, 0, tamanho)
            if not vista:
                self._falhar("MapViewOfFile")
            try:
                for deslocamento, parte in zip(deslocamentos, partes):
                    ct.memmove(vista + deslocamento, parte, len(parte))
            finally:
                if not self._api.UnmapViewOfFile(vista):
                    self._falhar("UnmapViewOfFile")
        except BaseException:
            self._api.CloseHandle(identificador)
            raise
        return SecaoMemoria(nome, deslocamentos, lambda: self._api.CloseHandle(identificador))


class _ArquivoSocketPOSIX:
    """Envoltório de socket AF_UNIX duplex cujo `close()` força `shutdown(SHUT_RDWR)` antes de fechar o fd.

    @llmdoc Garante que qualquer thread bloqueada em `read`/`recv_into` acorde imediatamente quando `CanalResidente.fechar`
            é chamado, entregando EOF ao residente sem vazar descritor.
    """

    def __init__(self, sock, arquivo) -> None:
        """Guarda o socket original e seu `makefile` sem buffer.

        @param sock `socket.socket` conectado ao canal de controle.
        @param arquivo objeto retornado por `sock.makefile("rwb", buffering=0)`.
        @return None
        """
        self._sock = sock
        self._arquivo = arquivo
        self._fechado = False

    def __enter__(self):
        """Suporta uso em bloco `with tr.abrir_controle(...) as canal:`.

        @return _ArquivoSocketPOSIX a própria instância.
        """
        return self

    def __exit__(self, tipo, valor, tb) -> None:
        """Fecha o socket ao sair do bloco `with`.

        @param tipo tipo da exceção (ou None).
        @param valor instância da exceção (ou None).
        @param tb traceback (ou None).
        @return None
        """
        self.close()

    def __getattr__(self, nome: str):
        """Encaminha métodos de leitura/escrita ao `makefile` subjacente.

        @param nome atributo solicitado.
        @return Any atributo do `makefile`.
        """
        return getattr(self._arquivo, nome)

    def close(self) -> None:
        """Faz shutdown no socket (acordando leitores pendentes) e fecha `makefile` e `sock`.

        @return None
        @llmdoc Idempotente e sem propagar `OSError` do `shutdown` em socket já encerrado pelo par.
        """
        if self._fechado:
            return
        self._fechado = True
        try:
            import socket
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._arquivo.close()
        finally:
            self._sock.close()


class TransportePOSIX:
    """Transporte nativo POSIX/Linux do residente: sockets AF_UNIX, SO_PEERCRED, `/proc` e SharedMemory (`/dev/shm`).

    @llmdoc Espelho de `TransporteWin32` com a mesma interface (`abrir_controle`, `abrir_pipes_troca`,
            `saida_disponivel`, `criar_secao_memoria`).
    """

    def __init__(self):
        """Confirma plataforma POSIX.

        @return None
        @throws RuntimeError No Windows.
        """
        if os.name == "nt":
            raise RuntimeError("TransportePOSIX requires a POSIX/Linux environment")

    def abrir_controle(self, nome: str, identidade: dict, prazo: float):
        """Conecta ao socket AF_UNIX de controle do residente e autentica `(PID, starttime)` via `SO_PEERCRED`.

        @param nome Nome lógico do canal (ou caminho absoluto do socket).
        @param identidade `{"PID": int, "criacao_FILETIME": int}` (starttime de `/proc/<pid>/stat`).
        @param prazo Tempo máximo de espera em segundos.
        @return io.BufferedRWPair | io.FileIO Fluxo binário duplex sem buffer.
        @throws RuntimeError Residente saiu, identidade divergente ou timeout; OSError em falha de socket.
        """
        import socket
        import struct
        from napkin.plataforma import caminho_canal_controle, identidade_processo_posix

        esperado = (int(identidade["PID"]), int(identidade["criacao_FILETIME"]))
        try:
            atual = identidade_processo_posix(esperado[0])
        except OSError as erro:
            raise RuntimeError("registered resident (PID %d) is not active: %s" % (esperado[0], erro)) from erro
        if (atual["PID"], atual["criacao_FILETIME"]) != esperado:
            raise RuntimeError("resident PID/creation time differ from the registry: the registry belongs to another load")
        caminho = caminho_canal_controle(nome)
        limite = time.monotonic() + prazo
        while True:
            try:
                atual = identidade_processo_posix(esperado[0])
            except OSError:
                raise RuntimeError("registered resident exited while waiting for the control channel") from None
            if (atual["PID"], atual["criacao_FILETIME"]) != esperado:
                raise RuntimeError("resident creation time changed while waiting for the control channel")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(max(0.1, min(1.0, limite - time.monotonic())))
                sock.connect(caminho)
                sock.settimeout(None)
                if hasattr(socket, "SO_PEERCRED"):
                    cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                    peer_pid, _peer_uid, _peer_gid = struct.unpack("3i", cred)
                    if peer_pid != esperado[0]:
                        raise RuntimeError("control socket server (PID %d) is not the registered resident (%d)"
                                           % (peer_pid, esperado[0]))
                atual2 = identidade_processo_posix(esperado[0])
                if (atual2["PID"], atual2["criacao_FILETIME"]) != esperado:
                    raise RuntimeError("resident creation time changed during the connection")
                return _ArquivoSocketPOSIX(sock, sock.makefile("rwb", buffering=0))
            except (FileNotFoundError, ConnectionRefusedError, TimeoutError, socket.timeout):
                sock.close()
                if time.monotonic() >= limite:
                    raise RuntimeError("resident channel busy or missing for %.0f s" % prazo) from None
                time.sleep(min(0.1, max(0.0, limite - time.monotonic())))
            except BaseException:
                sock.close()
                raise

    def abrir_pipes_troca(self, entrada: str, saida: str):
        """Conecta os dois sockets AF_UNIX da troca na ordem `(entrada, saida)`.

        @param entrada Caminho do socket de entrada do protocolo (o motor lê).
        @param saida Caminho do socket de saída do protocolo (o motor escreve).
        @return tuple (arquivo binário de escrita sem buffer, arquivo binário de leitura com buffer).
        @throws OSError Socket recusado.
        """
        import socket

        sock_ent = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock_ent.connect(entrada)
            escrita = sock_ent.makefile("wb", buffering=0)
        except BaseException:
            sock_ent.close()
            raise
        sock_ent.close()
        sock_sai = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock_sai.connect(saida)
            leitura = sock_sai.makefile("rb")
        except BaseException:
            sock_sai.close()
            escrita.close()
            raise
        sock_sai.close()
        return escrita, leitura

    def saida_disponivel(self, leitura) -> int | None:
        """Verifica sem bloquear se há bytes prontos no socket de saída da troca.

        @param leitura Arquivo retornado por `abrir_pipes_troca`.
        @return int | None `>0` com bytes prontos, `0` se vazio e aberto, `None` em EOF/fechado.
        @throws OSError Erro de socket inesperado.
        @llmdoc Usa `select.select` + `MSG_PEEK | MSG_DONTWAIT` no `SocketIO._sock` (ou `FIONREAD` como fallback).
        """
        import select
        import socket

        pronto, _, _ = select.select([leitura.fileno()], [], [], 0.0)
        if not pronto:
            return 0
        bruto = getattr(leitura, "raw", leitura)
        sock = getattr(bruto, "_sock", None)
        if sock is not None:
            try:
                amostra = sock.recv(4096, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            except BlockingIOError:
                return 0
            except (ConnectionResetError, BrokenPipeError):
                return None
            return len(amostra) if amostra else None
        import fcntl
        import struct
        buf = struct.pack("I", 0)
        qtd = struct.unpack("I", fcntl.ioctl(leitura.fileno(), 0x541B, buf))[0]
        return qtd if qtd > 0 else None

    def criar_secao_memoria(self, nome: str, partes: list[bytes]) -> "SecaoMemoria":
        """Cria um objeto de memória compartilhada POSIX (`/dev/shm/<nome>`) com os pixels BF16 alinhados a 64 B.

        @param nome Nome da seção (ASCII sem barras internas, ex.: `mk395-visao-<pid>-<n>`).
        @param partes Lista de buffers BF16 das imagens.
        @return SecaoMemoria Com `nome`, `deslocamentos` e callback `fechar()` que executa `close()` + `unlink()`.
        @throws OSError Se a criação em `/dev/shm` falhar ou o nome já existir.
        """
        from multiprocessing import shared_memory

        limpo = nome.lstrip("/").replace("\\", "-")
        deslocamentos, tamanho = deslocamentos_alinhados([len(parte) for parte in partes])
        shm = shared_memory.SharedMemory(name=limpo, create=True, size=tamanho)
        try:
            for deslocamento, parte in zip(deslocamentos, partes):
                shm.buf[deslocamento:deslocamento + len(parte)] = parte
        except BaseException:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            raise

        def fechar() -> None:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

        return SecaoMemoria(limpo, deslocamentos, fechar)


class TravaGPU:
    """Trava exclusiva do HTTP, sem espera (Windows `PosseWindows` ou POSIX `PossePOSIX`/`flock`).

    @llmdoc Usa `PosseWindows` no Windows e `PossePOSIX` (ou arquivo explícito em testes) no POSIX.
    """

    def __init__(self, caminho: str | None = None, *, identificador_posse: str | None = None):
        """Prepara a posse sem abrir o recurso.

        @param caminho Caminho opcional de isolamento dos testes (None usa a trava nomeada global ou por modelo).
        @param identificador_posse Identificador opcional do modelo para escopar em `Global\\MK395.RESIDENT.<id>`.
        @return None
        @llmdoc Com `identificador_posse` informado e `caminho=None`, cada modelo co-residente toma a sua própria
                trava nomeada (`PosseWindows` ou `PossePOSIX`), permitindo `2+` objetos `MotorReal` no mesmo processo
                Python sem `BancadaOcupada`. Sem `identificador_posse`, mantém `NOME_GPU` retrocompatível.
        """
        nome_posse = nome_posse_modelo(identificador_posse)
        self.caminho = caminho if caminho is not None else nome_posse
        self._arquivo = None
        self._posse = None
        if os.name == 'nt':
            nome = (nome_posse if caminho is None
                    else NOME_GPU + '.' + os.path.normcase(os.path.abspath(caminho)).replace('\\', '/'))
            self._posse = PosseWindows(nome)
        elif caminho is None:
            self._posse = PossePOSIX(nome_posse)

    @property
    def tomada(self) -> bool:
        """Diz se esta instância segura a trava.

        @return bool
        @llmdoc Sem efeito colateral.
        """
        return self._posse.tomada if self._posse is not None else self._arquivo is not None

    def tomar(self) -> None:
        """Toma a trava sem bloquear.

        @return None
        @throws ErroResidente bancada ocupada ou erro ao abrir o evento de exclusão.
        @llmdoc Idempotente quando já tomada por esta instância.
        """
        if self._posse is not None:
            try:
                tomada = self._posse.tentar()
            except OSError as erro:
                raise ErroResidente(f'native GPU lock failure: {erro}') from erro
            if not tomada:
                raise BancadaOcupada(f'bench busy: {self.caminho} is taken; real engine refused')
            return
        if self.tomada:
            return
        import fcntl

        arquivo = open(self.caminho, "a")
        try:
            fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            arquivo.close()
            raise BancadaOcupada("bench busy: %s is taken (triage or capture); real engine refused"
                                % self.caminho) from None
        except BaseException:
            arquivo.close()
            raise
        self._arquivo = arquivo

    def soltar(self) -> None:
        """Solta a trava, se tomada.

        @return None
        @throws OSError em erro ao fechar o recurso.
        @llmdoc Pode ser chamada pela thread de cessão, diferente da que abriu a troca.
        """
        if self._posse is not None:
            self._posse.soltar()
        elif self._arquivo is not None:
            self._arquivo.close()
            self._arquivo = None


class CanalResidente:
    """Canal de controle do residente: uma linha JSON ASCII por pedido e por resposta.

    @llmdoc `ensure_ascii=True` mantém cada pedido em uma linha ASCII pura; o leitor JSON do residente decodifica
            escapes `\\uXXXX` (inclusive pares substitutos) para UTF-8.
    """

    def __init__(self, arquivo):
        """Guarda o arquivo binário duplex já autenticado.

        @param arquivo objeto com write/readline/close em bytes.
        @return None
        @llmdoc A posse do arquivo passa ao canal.
        """
        self._arquivo = arquivo

    def enviar(self, pedido: dict) -> None:
        """Envia um pedido.

        @param pedido dict serializável.
        @return None
        @throws OSError canal fechado.
        @llmdoc ensure_ascii pelo motivo do cabeçalho da classe.
        """
        escrever_tudo(self._arquivo, (json.dumps(pedido, ensure_ascii=True) + "\n").encode("ascii"))

    def receber(self) -> dict:
        """Recebe a próxima resposta.

        @return dict resposta.
        @throws ErroResidente canal fechado no meio da conversa.
        @llmdoc Bloqueia até a próxima linha.
        """
        linha = self._arquivo.readline()
        if not linha.endswith(b"\n"):
            raise ErroResidente("resident channel closed mid-conversation")
        return json.loads(linha)

    def fechar(self) -> None:
        """Fecha a sessão de controle (EOF): com manter_vivo o residente mantém os pesos e reabre o canal.

        @return None
        @llmdoc Idempotente; nunca envia `encerrar`.
        """
        if not self._arquivo.closed:
            self._arquivo.close()


class SessaoTroca:
    """Uma troca do motor no residente: canal, pipes do protocolo, stderr e resposta final.

    @llmdoc Ciclo: abrir (estado limpo, pedido `motor`, `conectar`, pipes), esperar_pronto, comandos de protocolo,
            encerrar (EOF da entrada, `fim` do residente conferido, canal fechado). Falha no meio fecha os pipes e o
            canal sem matar nada; o residente decide e registra a contaminação.
    """

    def __init__(self, transporte, registro: dict, motor_dll: str, argv: list[str], caminho_stderr: Path,
                 rotulo: str, prazo_controle_s: float):
        """Guarda o que a troca precisa; não abre nada.

        @param transporte objeto com abrir_controle e abrir_pipes_troca.
        @param registro registro compartilhado conferido.
        @param motor_dll caminho da DLL do motor.
        @param argv argv completo do serve para esta troca.
        @param caminho_stderr arquivo novo do stderr do motor (criado vazio em abrir).
        @param rotulo rótulo da troca no log do residente.
        @param prazo_controle_s prazo para conseguir o canal de controle.
        @return None
        @llmdoc O arquivo de stderr precisa existir vazio: o residente o abre com OPEN_EXISTING e recusa se não vazio.
                As linhas do pipe de saída que não são do protocolo (PREFIXO_FORA_PROTOCOLO) vão todas para
                `caminho_fora_protocolo`, ao lado do stderr da troca; o erro cita só as do intervalo da falha.
        """
        self.transporte, self.registro, self.motor_dll = transporte, registro, motor_dll
        self.argv, self.caminho_stderr, self.rotulo = list(argv), Path(caminho_stderr), rotulo
        self.caminho_fora_protocolo = self.caminho_stderr.parent / ARQUIVO_FORA_PROTOCOLO
        self.prazo_controle_s = prazo_controle_s
        self.canal = None
        self.escrita = self.leitura = None
        self.troca = None
        self.final = None
        self.respostas = []
        self._fio = None

    def abrir(self) -> None:
        """Conecta ao residente, confere o estado, pede a troca e conecta os pipes.

        @return None
        @throws ErroResidente residente não persistente, contaminado, recusa ou erro da troca; RuntimeError/OSError
                do transporte.
        @llmdoc Nenhum pedido `motor` sai sem `estado` com manter_vivo=true e contaminado=false.
        """
        self.canal = CanalResidente(self.transporte.abrir_controle(
            self.registro["controle"], self.registro["identidade_servidor_controle"], self.prazo_controle_s))
        self.canal.enviar({"comando": "estado"})
        estado = self.canal.receber()
        self.respostas.append(estado)
        if estado.get("etapa") != "estado" or estado.get("manter_vivo") is not True:
            raise ErroResidente("control channel does not belong to a persistent resident: %r" % estado)
        if estado.get("contaminado") is not False:
            raise ErroResidente("resident contaminated; no exchange requested: %r" % estado.get("motivo", estado))
        self.caminho_stderr.parent.mkdir(parents=True, exist_ok=True)
        with self.caminho_stderr.open("xb"):
            pass
        self.canal.enviar({"comando": "motor", "dll": str(self.motor_dll), "argv": self.argv,
                           "erros": str(self.caminho_stderr), "rotulo": self.rotulo})
        resposta = self.canal.receber()
        self.respostas.append(resposta)
        if resposta.get("etapa") != "conectar":
            raise ErroResidente("resident refused the exchange: %r" % resposta)
        self.troca = resposta.get("troca")
        self.escrita, self.leitura = self.transporte.abrir_pipes_troca(resposta["entrada"], resposta["saida"])
        self._fio = threading.Thread(target=self._esperar_final, name="mk395-troca-%s" % self.troca, daemon=True)
        self._fio.start()

    def _esperar_final(self) -> None:
        """Lê a resposta final da troca no canal (vem quando o motor sai).

        @return None
        @llmdoc Guarda a resposta (ou o erro do canal) em `final`; quem consome confere depois.
        """
        try:
            self.final = self.canal.receber()
        except BaseException as erro:
            self.final = {"etapa": "canal", "erro": type(erro).__name__ + ": " + str(erro)}
        self.respostas.append(self.final)

    def motor_saiu(self) -> bool:
        """Diz se o motor da troca já terminou.

        @return bool True quando a resposta final chegou.
        @llmdoc Sem bloqueio.
        """
        return self._fio is not None and not self._fio.is_alive()

    def esperar_pronto(self, prazo: float) -> None:
        """Espera a linha nativa de prontidão do motor no stderr da troca.

        @param prazo segundos máximos.
        @return None
        @throws ErroResidente motor saiu antes da prontidão ou prazo esgotado.
        @llmdoc Quando o motor gravou por que saiu (`causa_da_falha`), o erro é só esse texto: é ele que chega à resposta
                da API (falta de memória, por exemplo). Sem a causa, o erro leva a resposta do residente e a saída do motor.
        """
        limite = time.monotonic() + prazo
        while True:
            dados = self.caminho_stderr.read_bytes()
            if MARCA_PRONTO in dados[:dados.rfind(b"\n") + 1]:
                return
            if self.motor_saiu():
                saida = self.drenar_saida()
                causa = self.causa_da_falha()
                raise ErroResidente(causa if causa is not None else self.com_saida_fora_protocolo(
                    "engine exited before it was ready: %r" % self.final, saida))
            if time.monotonic() >= limite:
                raise ErroResidente("engine readiness not observed within %.0f s" % prazo)
            time.sleep(0.05)

    def comando_bruto(self, linha: str) -> str:
        """Envia uma linha do protocolo e devolve a resposta sem interpretá-la.

        @param linha comando sem a quebra de linha.
        @return str resposta sem espaços nas pontas, inclusive `recusado ...` e `recusado_seq ...`.
        @throws ErroResidente saída do protocolo fechada (motor saiu).
        @llmdoc Canal do CondutorLote: `recusado <motivo>` recusa só a linha e a troca segue, e quem interpreta é o
                `protocolo_lote`. Linha que
                começa por PREFIXO_FORA_PROTOCOLO não é resposta: vai para o arquivo da troca e a leitura segue até a
                resposta ou o EOF; no EOF, o erro cita só as linhas lidas nesta chamada (uma linha de sucesso da
                carga lida horas antes não aparece como causa).
        """
        escrever_tudo(self.escrita, (linha + "\n").encode("ascii"))
        desta_chamada: list[str] = []
        while True:
            resposta = self.leitura.readline()
            if not resposta.endswith(b"\n"):
                if resposta:
                    self._guardar_fora_protocolo(resposta, desta_chamada)
                raise ErroResidente(self.com_saida_fora_protocolo(
                    "engine closed the protocol (final response: %r)" % self.final, desta_chamada))
            if not resposta.startswith(PREFIXO_FORA_PROTOCOLO):
                return resposta.decode("ascii").strip()
            self._guardar_fora_protocolo(resposta, desta_chamada)

    def _guardar_fora_protocolo(self, linha: bytes, intervalo: list[str]) -> None:
        """Acrescenta uma linha do pipe de saída que não é do protocolo ao arquivo da troca e à lista do intervalo.

        @param linha bytes lidos do pipe (com ou sem a quebra de linha).
        @param intervalo linhas do intervalo em curso (uma chamada de `comando_bruto` ou uma drenagem), que o erro
               cita; recebe o texto e, se a gravação falhar, uma linha com o motivo.
        @return None
        @llmdoc Texto em UTF-8 com bytes inválidos trocados; linha vazia é ignorada. Só a thread que lê o pipe chama:
                a lista é local de quem chama, sem estado compartilhado entre fios.
        """
        texto = linha.decode("utf-8", errors="replace").strip()
        if not texto:
            return
        intervalo.append(texto)
        try:
            with self.caminho_fora_protocolo.open("a", encoding="utf-8") as arquivo:
                arquivo.write(texto + "\n")
        except OSError as erro:
            intervalo.append("(could not write %s: %s)" % (self.caminho_fora_protocolo, erro))

    def drenar_saida(self, prazo: float = PRAZO_DRENAR_SAIDA_S) -> list[str]:
        """Lê o que o motor deixou no pipe de saída depois de sair, até o EOF ou o prazo, sem bloquear.

        @param prazo segundos máximos de espera por bytes novos.
        @return list[str] as últimas LINHAS_FORA_PROTOCOLO linhas lidas (todas vão ao arquivo), mais a nota de que o
                pipe seguia aberto quando o prazo venceu ou de que a leitura falhou (OSError do transporte ou do
                `read1`, que encerra a drenagem sem esconder o erro da troca que a chamou).
        @llmdoc Só para depois que o motor saiu (`motor_saiu`): sem comando pendente, tudo o que estiver no pipe é
                saída fora do protocolo (a exceção da carga, por exemplo), com ou sem o prefixo. Nada de fio: a
                cada volta pergunta ao transporte quantos bytes já chegaram (`saida_disponivel`, PeekNamedPipe no
                Windows) e lê só esses com `read1`, que faz no máximo uma leitura e por isso não espera; sem bytes,
                dorme 50 ms até o prazo. Assim o `fechar` seguinte nunca disputa a trava do leitor com uma leitura
                presa. O leitor com buffer está vazio aqui: antes da prontidão nada foi lido, e depois do
                `separar_protocolo` o motor só escreve uma linha por resposta.
        """
        leitura = self.leitura
        if leitura is None or leitura.closed:
            return []
        linhas: list[str] = []
        resto = b""
        nota = None
        limite = time.monotonic() + prazo
        while True:
            try:
                disponivel = self.transporte.saida_disponivel(leitura)
                bloco = leitura.read1(disponivel) if disponivel else b""
            except OSError as erro:
                nota = "(reading the protocol output failed: %s: %s)" % (type(erro).__name__, erro)
                break
            if disponivel is None:
                break
            if disponivel == 0:
                if time.monotonic() >= limite:
                    nota = "(protocol output still open after %g s; stopped reading)" % prazo
                    break
                time.sleep(0.05)
                continue
            if not bloco:
                break
            *completas, resto = (resto + bloco).split(b"\n")
            for completa in completas:
                self._guardar_fora_protocolo(completa, linhas)
        if resto:
            self._guardar_fora_protocolo(resto, linhas)
        return linhas[-LINHAS_FORA_PROTOCOLO:] + ([nota] if nota else [])

    def causa_da_falha(self) -> str | None:
        """Exceção com que o motor encerrou esta troca, como ele a gravou no stderr.

        @return str | None o texto depois de `failed with exception: ` na última linha dessas, ou None se não há.
        @llmdoc O motor grava a linha e a descarrega antes de fechar o protocolo, então ela já está no arquivo quando a leitura
                do protocolo chega ao fim. Sem ela, o erro diria só que o motor saiu.
        """
        try:
            dados = self.caminho_stderr.read_bytes()
        except OSError:
            return None
        achadas = re.findall(rb"^RESULTADO \S+ failed with exception: (.+?)\s*$", dados, re.MULTILINE)
        return achadas[-1].decode("utf-8", errors="replace") if achadas else None

    def com_saida_fora_protocolo(self, mensagem: str, linhas: list[str]) -> str:
        """Acrescenta à mensagem de erro a causa gravada pelo motor e as linhas dele fora do protocolo do intervalo da falha.

        @param mensagem mensagem do erro.
        @param linhas linhas do intervalo (de `drenar_saida` ou da chamada de `comando_bruto`).
        @return str a mensagem, com as linhas (separadas por ` | `) e o arquivo onde também estão; sem linhas no
                intervalo, a indicação do arquivo quando a troca já escreveu nele (a falha pode ter sido citada antes,
                por exemplo no `comando_bruto` que antecede o `encerrar`), ou a nota de que a troca não escreveu nada
                fora do protocolo.
        @llmdoc Usada nos erros de saída do motor (`esperar_pronto`, `comando_bruto`, `encerrar`). Não repete linhas
                antigas do arquivo no erro (elas podem ser de sucesso, como a da carga), só aponta onde estão.
        """
        causa = self.causa_da_falha()
        if causa is not None:
            mensagem = "%s; engine error: %s" % (mensagem, causa)
            if not linhas:
                return mensagem
        if not linhas:
            if self.caminho_fora_protocolo.is_file() and self.caminho_fora_protocolo.stat().st_size:
                return "%s; no new engine output outside the protocol, earlier lines of this exchange in %s" % (
                    mensagem, self.caminho_fora_protocolo)
            return mensagem + "; no engine output outside the protocol"
        return "%s; engine output outside the protocol (also in %s): %s" % (
            mensagem, self.caminho_fora_protocolo, " | ".join(linhas))

    def linha_pronto(self) -> str:
        """Linha de prontidão do serve MTP, já observada no stderr.

        @return str a primeira linha completa que contém a marca de prontidão, sem a quebra.
        @throws ErroResidente prontidão ainda não escrita.
        @llmdoc O motor em lote declara a capacidade nela (`lote=<N>`); a troca em lote a confere antes da primeira
                linha do protocolo (`protocolo_lote.conferir_prontidao_lote`).
        """
        dados = self.caminho_stderr.read_bytes()
        for linha in dados[:dados.rfind(b"\n") + 1].splitlines():
            if MARCA_PRONTO in linha:
                return linha.decode("ascii", errors="replace").strip()
        raise ErroResidente("readiness line not yet written to the session stderr")

    def tamanho_stderr(self) -> int:
        """Bytes de linhas completas já escritas no stderr da troca.

        @return int deslocamento depois da última quebra de linha.
        @throws ErroResidente o arquivo encolheu durante a leitura (o motor só acrescenta).
        @llmdoc Marca o início das linhas de uma requisição. Lê só o fim do arquivo, de trás para a frente em blocos
                de BLOCO_FIM_STDERR bytes até achar uma quebra de linha, em vez do arquivo inteiro, que cresce a cada
                passo durante a vida da troca. O tamanho vem do próprio descritor aberto e o arquivo só cresce, então o
                resultado é o mesmo da leitura inteira feita naquele instante. Sem estado: as vagas do lote chamam em
                paralelo.
        """
        with self.caminho_stderr.open("rb") as arquivo:
            fim = os.fstat(arquivo.fileno()).st_size
            while fim > 0:
                inicio = max(0, fim - BLOCO_FIM_STDERR)
                arquivo.seek(inicio)
                bloco = arquivo.read(fim - inicio)
                if len(bloco) != fim - inicio:
                    raise ErroResidente("session stderr shrank while being read: %s" % self.caminho_stderr)
                quebra = bloco.rfind(b"\n")
                if quebra >= 0:
                    return inicio + quebra + 1
                fim = inicio
            return 0

    def ler_stderr(self, desde: int) -> str:
        """Linhas completas do stderr escritas a partir de `desde`.

        @param desde deslocamento em bytes devolvido por `tamanho_stderr` (0 = desde o início).
        @return str texto UTF-8 (bytes inválidos trocados).
        @llmdoc Linhas que o motor ainda não descarregou ficam para depois (stdout do motor vai ao mesmo arquivo).
                Lê só a partir de `desde` (seek), não o arquivo inteiro: a última quebra de linha do trecho é a última
                do arquivo quando há alguma depois de `desde`, e sem nenhuma as duas leituras dão texto vazio.
        """
        with self.caminho_stderr.open("rb") as arquivo:
            arquivo.seek(desde)
            dados = arquivo.read()
        return dados[:dados.rfind(b"\n") + 1].decode("utf-8", errors="replace")

    def encerrar(self, prazo: float | None = None) -> dict:
        """Fecha a entrada do protocolo (EOF), espera a resposta final do residente e fecha o canal.

        @param prazo segundos máximos de espera pela resposta final; None = sem limite.
        @return dict resposta final da troca.
        @throws ErroResidente motor terminou fora do contrato (código, contaminação) ou não respondeu no prazo.
        @llmdoc Não mata nada: sem resposta no prazo, a troca fica com o residente e o erro sobe. Só `etapa`, `codigo`
                e `contaminado` decidem: o residente da base B (ROCm 10.2) fecha a troca sem `hash_depois`, e o
                `hash_depois` (e o `hash_antes` do `conectar`) que o residente das produções 10.1 ainda manda chega
                na resposta devolvida e não é lido, porque a conferência do hash dos bancos saiu do motor.
        """
        try:
            if self.escrita is not None and not self.escrita.closed:
                self.escrita.close()
            if self._fio is not None:
                self._fio.join(prazo)
                if self._fio.is_alive():
                    raise ErroResidente("resident did not answer the end of the session in %s s" % prazo)
            final = self.final or {}
            if final.get("etapa") != "fim" or final.get("codigo") != 0 or final.get("contaminado") is not False:
                raise ErroResidente(self.com_saida_fora_protocolo("session ended outside the contract: %r" % final,
                                                                  self.drenar_saida()))
            return final
        finally:
            self.fechar()

    def fechar(self) -> None:
        """Fecha pipes e canal sem esperar nada (caminho de falha).

        @return None
        @llmdoc Idempotente. Com manter_vivo, EOF do canal entre operações concluídas preserva os pesos; com uma
                troca pendente o residente a retém e registra.
        """
        for arquivo in (self.escrita, self.leitura):
            if arquivo is not None and not arquivo.closed:
                try:
                    arquivo.close()
                except OSError:
                    pass
        if self.canal is not None:
            self.canal.fechar()


@dataclass(frozen=True)
class _PromptPreparado:
    """Prompt de um pedido já tokenizado e conferido, pronto para a troca.

    @llmdoc Saída de `MotorReal._preparar_prompt`, comum à conferência prévia e à geração: `ids` do prompt, `maximo`
            (limite de saída dado por `output_budget`), `plano` de prefill da base 0 (lido só pelo pré-aquecimento do
            Engram), `paradas` do pedido, `raciocinio` (o prompt termina com `<think>` aberto) e `preparo`
            (ferramentas validadas, com o prefixo forçado que já está no fim de `ids`). Com imagens: `imagens`
            (`visao.ImagemNoPrompt`) e `chave` (chave de identidade
            do prefixo, `visao.chave_identidade`); sem imagens, vazios. `cru`: conclusão crua (`prompt` no pedido), sem
            template, raciocínio nem ferramentas. `ignorar_eos`, `usar_prefixo` e `logprobs` (None sem o pedido) vêm
            de `ignore_eos`, `cache_prompt` e `logprobs`.
    """

    ids: list
    maximo: int
    plano: list
    paradas: list
    raciocinio: bool
    preparo: PreparedTools
    imagens: tuple = ()
    chave: list | None = None
    anti_loop: bool = False
    thinking_budget: int | None = None
    temperatura: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    cru: bool = False
    ignorar_eos: bool = False
    usar_prefixo: bool = True
    logprobs: int | None = None


def _chave_pedido(pedido: dict) -> str:
    """Chave do prompt preparado de um pedido, entre a conferência prévia e a geração.

    @param pedido dict do contrato, com os dados do JSON da requisição (textos, números, booleanos, listas e dicts).
    @return str `repr` do pedido inteiro.
    @llmdoc O `repr` distingue tipo e valor (`1`, `1.0` e `True`; lista e tupla; texto com as aspas escapadas) e a
            ordem das chaves, então duas chaves iguais vêm de pedidos com a mesma forma exata, inclusive o `id`.
            Qualquer mudança no pedido entre a conferência e a geração muda a chave e a geração prepara de novo.
    """
    return repr(pedido)


class _PreaquecimentoVaga:
    """Pré-aquecimento Engram (E16) de uma requisição do lote, com a base e o plano que a vaga recebe na admissão.

    @llmdoc Criado por `MotorReal.generate` nos modelos com Engram. Quando a requisição vai esperar a
            abertura de uma troca (nenhum condutor vivo), `antecipar` começa já o pré-aquecimento com a base 0 e o
            plano da base 0, para sobrepor os pedaços 0 e 1 ao preparo da troca.
            Na admissão, `admitir` (o `preaquecer` do `CondutorLote.admitir`, sob a condição do condutor) aproveita o
            antecipado se a base efetiva for 0; senão inicia outro com a base e o plano efetivos e deixa o antecipado
            para `encerrar`, fora da condição. Sem antecipado, o pré-aquecimento começa na admissão.
            Nada aqui escreve no protocolo: as linhas da vaga não mudam.
    """

    def __init__(self, aquecedor: PreaquecimentoEngram, ids: list[int], plano_base_zero: list[int]):
        """Guarda o aquecedor do motor e o prompt, sem começar nada.

        @param aquecedor PreaquecimentoEngram do motor (mapa e vistas já abertos).
        @param ids IDs do prompt.
        @param plano_base_zero plano de prefill da base 0 (`_PromptPreparado.plano` do lote).
        @return None
        @llmdoc As threads só nascem em `antecipar` ou em `admitir`.
        """
        self._aquecedor, self._ids, self._plano_base_zero = aquecedor, ids, list(plano_base_zero)
        self._antecipado: PreaquecimentoRequisicao | None = None
        self._ativo: PreaquecimentoRequisicao | None = None
        self._descartado: PreaquecimentoRequisicao | None = None
        self._substituidos: list[PreaquecimentoRequisicao] = []
        self._usou_antecipado = False
        self._recibo: dict | None = None
        self._encerrado = False
        self._trava = threading.Lock()

    def antecipar(self) -> None:
        """Começa o pré-aquecimento antes da abertura da troca, com a base 0 e o plano da base 0.

        @return None
        @throws ValueError plano que não cobre o prompt.
        @llmdoc Só chamado sem condutor vivo: troca nova não tem prefixo guardado, então a base da admissão é 0, salvo
                se outra vaga da mesma troca nova guardar este prefixo antes da admissão (caso tratado em `admitir`).
        """
        self._antecipado = self._aquecedor.iniciar(self._ids, self._plano_base_zero, base=0)

    def admitir(self, base: int, plano: list[int]) -> PreaquecimentoRequisicao | None:
        """Pré-aquecimento da vaga para a base e o plano efetivos (o `preaquecer` da admissão do condutor).

        @param base base efetiva escolhida pelo condutor.
        @param plano plano efetivo a partir da base.
        @return PreaquecimentoRequisicao | None o que a sequência avisa a cada `bloco`, ou None sem linha `bloco` ou
                depois de `encerrar`.
        @throws ValueError base ou plano que não cobrem o prompt.
        @llmdoc Roda sob a condição do condutor: não junta threads (o antecipado não aproveitado só é juntado em
                `encerrar`). Com base 0 o plano efetivo é sempre o da base 0 com que o antecipado começou (o condutor
                usa o plano recebido, ou `plano_prefill_reaproveitado(len(ids), 0, capacidade_linha)` com o mesmo
                `pedaco_lote` do `_preparar_prompt`), então só a base decide. Uma segunda chamada vem da readmissão
                com base 0 depois de o HOST recusar o `entrar` pela árvore Radix, na thread do condutor: o ativo
                anterior vai para os substituídos, também juntados só em `encerrar`, e um novo começa com a base e o
                plano novos. A trava é a mesma do `encerrar`: depois dele nada começa (devolve None), para nenhuma
                thread ficar sem quem a junte.
        """
        with self._trava:
            if self._encerrado:
                return None
            if self._ativo is not None:
                self._substituidos.append(self._ativo)
            if self._antecipado is not None and base == 0:
                self._ativo, self._usou_antecipado = self._antecipado, True
            else:
                if self._antecipado is not None:
                    self._descartado = self._antecipado
                self._ativo = self._aquecedor.iniciar(self._ids, plano, base=base)
            self._antecipado = None
            return self._ativo

    def encerrar(self) -> dict | None:
        """Junta as threads desta requisição e devolve o recibo do pré-aquecimento que a vaga usou.

        @return dict | None recibo de `PreaquecimentoRequisicao.encerrar` mais `antecipado` (começou antes da
                abertura da troca) e `antecipado_descartado` (houve antecipado não aproveitado); None se a vaga não teve
                pré-aquecimento (plano sem `bloco`, ou saída antes da admissão).
        @llmdoc Idempotente: a segunda chamada devolve o mesmo recibo. Chamado no primeiro token (a thread não disputa
                o decode) e no `finally` de `generate` (saídas antes do decode e antes da admissão), sempre pela
                thread da requisição. Sob a trava do `admitir`, marca o encerramento e copia o que existe; as junções
                ficam fora dela, porque depois da marca nenhum `admitir` começa outro.
        """
        with self._trava:
            if self._encerrado:
                return self._recibo
            self._encerrado = True
            sobras = (self._antecipado, self._descartado, *self._substituidos)
            ativo, usou_antecipado, descartou = self._ativo, self._usou_antecipado, self._descartado is not None
        for sobra in sobras:
            if sobra is not None:
                sobra.encerrar()
        if ativo is not None:
            self._recibo = dict(ativo.encerrar(), antecipado=usou_antecipado, antecipado_descartado=descartou)
        return self._recibo


def _caminho_leitura_local(caminho: str) -> Path:
    """Resolve um caminho de checkpoint para leitura local no Windows ou no WSL.

    @param caminho Caminho Windows (`C:\\...`) ou POSIX.
    @return Path legível no sistema operacional corrente.
    @llmdoc Converte `X:\\...` para `/mnt/x/...` quando executado sob Linux/WSL para permitir testes em CPU.
    """
    texto = str(caminho or "").strip()
    if os.name != "nt" and len(texto) >= 3 and texto[1] == ":" and texto[2] in ("\\", "/"):
        unidade = texto[0].lower()
        resto = texto[3:].replace("\\", "/")
        return Path("/mnt") / unidade / resto
    return Path(texto)


def _nome_e_pasta_caminho(caminho: str | None) -> tuple[str | None, str | None]:
    """Extrai o nome do arquivo e o nome da pasta pai sem depender do separador do SO.

    @param caminho Caminho Windows ou POSIX, ou None.
    @return Tupla `(nome_arquivo, nome_pasta_pai)`.
    @llmdoc Mantém consistência quando caminhos Windows são inspecionados em testes rodando no Linux.
    """
    if not caminho:
        return None, None
    partes = [p for p in str(caminho).replace("\\", "/").split("/") if p]
    if not partes:
        return None, None
    nome = partes[-1]
    pasta = partes[-2] if len(partes) >= 2 else None
    return nome, pasta


def identificar_modelo_ativo(pasta_pesos: str, motor_dll: str | None, vagas: int, contexto_max: int,
                             rota_lote: str, gdn_mxfp4_modo: int) -> dict:
    """Identifica o modelo carregado a partir do `config.json` dos pesos e dos metadados da configuração.

    @param pasta_pesos Pasta do checkpoint de pesos.
    @param motor_dll Caminho da biblioteca ativa do motor.
    @param vagas Capacidade de vagas concorrentes.
    @param contexto_max Contexto máximo por vaga em tokens.
    @param rota_lote Rota do lote (`NPU_entrada`, etc.).
    @param gdn_mxfp4_modo Código `gdn_mxfp4` (0=INT8 padrão, 1..6=modo `-fast` W4A16).
    @return Dicionário estruturado descrevendo o modelo ativo (`id`, `nome`, arquitetura, dimensões, pesos, DLL e modo GDN).
    @llmdoc Lê `<pasta_pesos>/config.json` apenas uma vez na inicialização do `MotorReal`, sem tocar GPU nem
            alterar o SHA-256 de `motor-real.json`. Família fora das conhecidas leva o `api_id` que o catálogo dá
            ao nome da pasta dos pesos, ou o próprio nome da pasta quando o catálogo não o lista.
            Quando `gdn_mxfp4_modo != 0`, o `id` e o `nome` recebem o sufixo `-fast` mantendo `familia_ui` na base.
            Pasta de uma variante importada (`napkin-import.json`) dá o `id` da variante, com `familia_ui` do modelo base.
    """
    familia = None
    arquitetura = None
    camadas = None
    oculto = None
    especialistas = None
    top_k = None
    hc_posto = None
    caminho_cfg = _caminho_leitura_local(pasta_pesos) / "config.json"
    if caminho_cfg.is_file():
        cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        familia = cfg.get("model_type")
        arquitetura = next(iter(cfg.get("architectures") or ()), None)
        texto_cfg = cfg.get("text_config", cfg)
        camadas, oculto, especialistas, top_k, hc_posto = (texto_cfg.get(chave) for chave in (
            "num_hidden_layers", "hidden_size", "num_experts", "num_experts_per_tok", "hc_lowrank"))

    texto_busca = f"{pasta_pesos or ''} {motor_dll or ''}".lower()
    familia_fixa: str | None = None
    if (familia == "qwen4_exp" or arquitetura == "Qwen4ExpForConditionalGeneration"
            or (camadas == 48 and oculto == 2560 and especialistas == 512)):
        id_base = "Qwen3.8-Flash-Next"
        familia_fixa = "qwen3.8-flash-next"
    elif (familia == "qwen4_moe" or arquitetura == "Qwen4MoeForConditionalGeneration"
          or (camadas == 40 and oculto == 2048 and especialistas == 256)
          or ("qwen4" in texto_busca and "35b" in texto_busca)):
        id_base = "Qwen4-35B-A3B"
        familia_fixa = "qwen4-35b-a3b"
    elif (familia == "muse_glimmer" or arquitetura == "MuseGlimmerForConditionalGeneration"
          or (camadas == 52 and oculto == 6656)):
        id_base = "Muse-Glimmer-1.5-30B"
        familia_fixa = "muse-glimmer-1.5"
    elif (familia == "nemochonk" or (camadas == 44 and oculto == 3072 and especialistas == 512)):
        id_base = "Mistral-5-Nano"
        familia_fixa = "mistral-5-nano"
    else:
        caminho_params = _caminho_leitura_local(pasta_pesos) / "params.json"
        if caminho_params.is_file():
            try:
                prm = json.loads(caminho_params.read_text(encoding="utf-8"))
                if isinstance(prm, dict) and prm.get("dim") == 3072 and prm.get("vocab_size") == 262144:
                    id_base = "Mistral-5-Nano"
                    familia_fixa = "mistral-5-nano"
                    familia = "nemochonk"
                    camadas, oculto, especialistas, top_k = 44, 3072, 512, 10
                else:
                    id_base = _nome_e_pasta_caminho(pasta_pesos)[0]
            except (OSError, json.JSONDecodeError):
                id_base = _nome_e_pasta_caminho(pasta_pesos)[0]
        else:
            id_base = _nome_e_pasta_caminho(pasta_pesos)[0]
    familia_ui = familia_fixa or id_base.lower().replace(" ", "-")
    do_catalogo = _modelo_do_catalogo(familia_ui)
    if do_catalogo is not None:
        id_base = do_catalogo["api_id"]
        familia_ui = do_catalogo["id"]
    variante = ler_manifesto(caminho_cfg.parent)
    if variante is not None:
        id_base, familia_ui = variante["api_id"], variante["base"]
    modo_gdn = interpretar_modo_gdn_mxfp4(gdn_mxfp4_modo)
    id_canonico = id_no_modo_gdn(id_base, modo_gdn, familia_ui) if modo_gdn else id_base
    dll_nome, dll_pasta = _nome_e_pasta_caminho(motor_dll)
    return {
        "id": id_canonico,
        "name": id_canonico,
        "ui_family": familia_ui,
        "family": familia,
        "architecture": arquitetura,
        "layers": camadas,
        "hidden": oculto,
        "experts": especialistas,
        "top_k": top_k,
        "hc_rank": hc_posto,
        "weights_dir": str(pasta_pesos),
        "dll": dll_nome,
        "dll_dir": dll_pasta,
        "mode": MODO_LOTE,
        "batch_route": rota_lote,
        "slots": vagas,
        "max_context": contexto_max,
        "gdn_mxfp4": modo_gdn != 0,
        "gdn_mxfp4_mode": modo_gdn,
    }


class MotorReal(Engine):
    """Motor sobre o residente dos pesos (canal de controle, troca, protocolo de linha do serve).

    @llmdoc `capacidade` requisições ao mesmo tempo numa troca só, com o perfil `perfis_vagas["<N>"]`. Erro de pedido,
            de residente ou de motor vira evento `error`; a falha fica em `state()["real_engine"]["last_error"]`. Nada
            aqui encerra ou força o residente.
    """

    def __init__(self, configuracao: str | dict | None = None, *, compartilhado: str | None = None,
                 registro_residente: str | os.PathLike | None = None,
                 identificador_posse: str | None = None,
                 orcamento_gpu_mb: int | None = None,
                 orcamento_ram_gb: int | float | None = None,
                 multi_residente: bool | int | None = None,
                 diretorio_trocas: str = "dados/motor_real",
                 variaveis_template: dict | None = None, liberar_apos_ocioso_s: float | None = 300.0,
                 intervalo_cessao_s: float | None = None,
                 vagas: int | None = None, perfis_vagas: dict | None = None,
                 transporte=None, tokenizador=None, trava_gpu=None, sonda_fila=None):
        """Liga o motor real: lê a configuração e o perfil de vagas e toma a trava da bancada.

        @param configuracao caminho de um JSON ou dict com os mesmos nomes dos parâmetros abaixo (os parâmetros
               explícitos prevalecem); aceita ainda as CHAVES_DE_OUTROS_LEITORES, que não usa.
        @param compartilhado caminho do registro `compartilhado.json` da carga (obrigatório).
        @param diretorio_trocas pasta onde cada troca ganha seu stderr (tem de ser visível ao residente no Windows).
        @param variaveis_template variáveis do chat template (`enable_thinking`, `reasoning_effort`).
        @param liberar_apos_ocioso_s ociosidade que libera a troca, o canal e a trava da GPU; None = só em
               `shut_down()` (e o vigia da cessão fica parado).
        @param intervalo_cessao_s intervalo do vigia que cede a sessão ociosa à fila da GPU (SondaWindows ou
               SondaPOSIX); None = sem vigia e sem sonda.
        @param vagas número de vagas do start: 1 (padrão, ausente também), 2 ou 4; explícito (o `--slots` do
               `__main__`) sobrepõe a chave `vagas` da configuração.
        @param perfis_vagas perfis {"1"|"2"|"4": {motor_dll, manifesto_referencia, lote_rota, lote_pedaco_M8B,
               lote_prefixo_reaproveitado="vaga"} e as opcionais}, com a chave do N obrigatória
               (`conferir_perfis_vagas`).
        @param transporte injeção para testes; padrão TransporteWin32 (criado na primeira troca).
        @param tokenizador injeção para testes; padrão TokenizadorCheckpoint (criado no primeiro uso).
        @param trava_gpu injeção para testes; padrão TravaGPU() nativa do Windows.
        @param sonda_fila injeção para testes: chamável sem argumentos que devolve o motivo da cessão ou None e
               levanta ErroSonda; padrão com `intervalo_cessao_s` ligado: SondaWindows no Windows, SondaPOSIX no Linux.
        @return None
        @throws ValueError registro, manifesto ou configuração inválidos (`vagas` fora de 1, 2 e 4, perfil ausente ou
                malformado, `pesos=` ausente no argv, campo desconhecido); ContextoForaDaRegra (ValueError) contexto por
                vaga acima de 262.144 com mais de uma vaga ou acima do `max_position_embeddings` dos pesos do `pesos=`
                do argv da troca, e LimiteDosPesosIlegivel (ValueError) esse limite ilegível
                (`conferir_contexto_do_perfil`, com a mesma pasta que o catálogo lê); OSError arquivos ilegíveis;
                ErroResidente bancada ocupada (a trava da GPU está com outro processo): recusa sem esperar.
        @llmdoc Só é construído por ordem explícita (`--engine-config`), sem fallback. O construtor não fala com o
                residente; a trava é a última coisa tomada, depois de toda conferência. O vigia da cessão não nasce
                aqui: começa no primeiro `_agendar_liberacao` com política de ociosidade (a partida autenticada do HTTP
                constrói com `liberar_apos_ocioso_s=None` e só depois aplica a política, então a trava fica com o motor
                durante a conferência do residente). Nos modelos com Engram, o mapa da tabela e as vistas dos
                shards só abrem na primeira requisição que precisar.
        """
        campos = {}
        if isinstance(configuracao, (str, os.PathLike)):
            campos = json.loads(Path(configuracao).read_text(encoding="utf-8"))
        elif isinstance(configuracao, dict):
            campos = dict(configuracao)
        elif configuracao is not None:
            raise ValueError("configuracao must be a JSON path or a dict")
        explicitos = {
            "compartilhado": compartilhado,
            "registro_residente": str(registro_residente) if registro_residente is not None else None,
            "identificador_posse": identificador_posse,
            "orcamento_gpu_mb": orcamento_gpu_mb,
            "orcamento_ram_gb": orcamento_ram_gb,
            "multi_residente": multi_residente,
            "variaveis_template": variaveis_template,
            "vagas": vagas,
            "perfis_vagas": perfis_vagas,
        }
        campos.update({k: v for k, v in explicitos.items() if v is not None})
        conhecidos = set(explicitos) | {"diretorio_trocas", "liberar_apos_ocioso_s", "intervalo_cessao_s",
                                        *CHAVES_DE_OUTROS_LEITORES}
        desconhecidos = set(campos) - conhecidos
        if desconhecidos:
            raise ValueError("unknown configuration fields: %s" % ", ".join(sorted(desconhecidos)))
        reg_especifico = campos.get("registro_residente")
        reg_compartilhado = campos.get("compartilhado")
        if reg_especifico and reg_compartilhado and os.path.abspath(str(reg_especifico)) != os.path.abspath(str(reg_compartilhado)):
            if registro_residente is not None and compartilhado is None:
                caminho_registro = str(reg_especifico)
            elif compartilhado is not None and registro_residente is None:
                caminho_registro = str(reg_compartilhado)
            else:
                raise ValueError("conflicting `registro_residente` and `compartilhado` paths")
        else:
            caminho_registro = str(reg_especifico or reg_compartilhado or "")
        if not caminho_registro:
            raise ValueError("MotorReal requires `compartilhado` or `registro_residente` (the resident load registry)")
        self.caminho_registro_residente = caminho_registro
        self.registro = ler_registro_compartilhado(caminho_registro)
        posse_cfg = campos.get("identificador_posse")
        if posse_cfg is not None and not isinstance(posse_cfg, str):
            raise ValueError("identificador_posse must be a string or None: %r" % (posse_cfg,))
        nome_posse_modelo(posse_cfg)
        self.identificador_posse = posse_cfg.strip() if isinstance(posse_cfg, str) and posse_cfg.strip() else None
        self.orcamento_gpu_mb = (
            _validar_orcamento_gpu_mb(campos["orcamento_gpu_mb"], "orcamento_gpu_mb")
            if campos.get("orcamento_gpu_mb") is not None else None
        )
        self.orcamento_ram_gb = (
            _validar_orcamento_ram_gb(campos["orcamento_ram_gb"], "orcamento_ram_gb")
            if campos.get("orcamento_ram_gb") is not None else None
        )
        self.multi_residente = (
            _validar_multi_residente(campos["multi_residente"], "multi_residente")
            if campos.get("multi_residente") is not None else None
        )
        self.diretorio_trocas = Path(campos.get("diretorio_trocas", diretorio_trocas)).resolve()
        ocioso = campos.get("liberar_apos_ocioso_s", liberar_apos_ocioso_s)
        self.liberar_apos_ocioso_s = None if ocioso is None else float(ocioso)
        cessao = campos.get("intervalo_cessao_s", intervalo_cessao_s)
        self.intervalo_cessao_s = None if cessao is None else float(cessao)
        if self.intervalo_cessao_s is not None and self.intervalo_cessao_s <= 0:
            raise ValueError("intervalo_cessao_s must be positive or None")
        var_cfg = campos.get("variaveis_template")
        if var_cfg is None:
            self.variaveis_template = {"enable_thinking": False}
        elif isinstance(var_cfg, dict) and "enable_thinking" not in var_cfg and "reasoning_effort" not in var_cfg:
            self.variaveis_template = {"enable_thinking": False, **var_cfg}
        else:
            self.variaveis_template = var_cfg
        self.capacidade = campos.get("vagas", 1)
        if (isinstance(self.capacidade, bool) or not isinstance(self.capacidade, int)
                or self.capacidade not in VAGAS_ACEITAS):
            raise ValueError("vagas accepts only %s: %r" % (", ".join(map(str, VAGAS_ACEITAS)), self.capacidade))
        if "perfis_vagas" not in campos:
            raise ValueError("MotorReal requires `perfis_vagas` with the profile \"%d\"" % self.capacidade)
        self._iniciar_perfil_lote(conferir_perfis_vagas(campos["perfis_vagas"]))
        opcoes_troca = opcoes_argv(self.argv_lote)
        # Fonte única da pasta dos pesos (tokenizador, modelo ativo, pré-aquecimento do Engram e limite de posições).
        self.pasta_pesos = opcoes_troca.get("pesos")
        if not self.pasta_pesos:
            raise ValueError("weights folder missing: no pesos= in the session argv")
        if "gdn_mxfp4" not in opcoes_troca:
            raise ValueError("GDN mode missing: no gdn_mxfp4= in the session argv")
        yarn_fator = float(opcoes_troca.get("yarn_fator", "1.0"))
        conferir_contexto_do_perfil(self.capacidade, self.contexto_max, self.pasta_pesos,
                                    pool_compartilhado=self._motor_nativo != "mistral5", yarn_fator=yarn_fator)
        self._preaquece_engram = pode_preaquecer(self.pasta_pesos)
        self._preaquecimento_engram: PreaquecimentoEngram | None = None
        self._trava_preaquecimento = threading.Lock()
        self._trava_lote = threading.Lock()
        self._condutor = None
        self._sessao_lote = None
        self._abertura_lote = None
        # Verdadeiro quando o `shut_down` deixou a trava da GPU tomada: a ociosidade e a cessão só voltam a soltá-la
        # depois que uma troca nova abre.
        self._trava_retida = False
        # Posto pelo coordenador do serviço de vários modelos: refaz a cota e devolve a configuração nova, ou None.
        self.refazer_cota: Callable[[], Path | None] | None = None
        self._ativas_lote = 0
        self._secoes_imagem = 0
        # Contadores do prefixo por vaga das trocas em lote já encerradas (o condutor vivo soma os dele no estado).
        self._prefixo_lote_acumulado = {"reuses": 0, "reused_tokens": 0, "invalidations": 0,
                                        "radix_cross_slot_reuses": 0, "last_invalidation_reason": None}
        self._transporte = transporte
        self._tokenizador = tokenizador
        self._preparados: dict[str, _PromptPreparado] = {}
        self._trava_preparados = threading.Lock()
        self._trava_estado = threading.Lock()
        self._temporizador = None
        self._trocas = 0
        if sonda_fila is not None:
            self._sonda_fila = sonda_fila
        elif self.intervalo_cessao_s is None:
            self._sonda_fila = None
        else:
            self._sonda_fila = SondaWindows() if os.name == "nt" else SondaPOSIX()
        self._vigia = None
        self._parar_vigia = threading.Event()
        self._estado = "idle"
        self._detalhe = {"mode": MODO_LOTE, "session": "absent", "switch": None,
                         "resident_pid": self.registro["identidade_servidor_controle"]["PID"],
                         "contaminated": None, "last_error": None, "stderr": None, "gpu_lock": False,
                         "lock_id": nome_posse_modelo(self.identificador_posse),
                         "multi_resident": bool(self.multi_residente),
                         "gpu_budget_mb": self.orcamento_gpu_mb,
                         "ram_budget_gb": self.orcamento_ram_gb,
                         "release_after_idle_s": self.liberar_apos_ocioso_s,
                         "yield_interval_s": self.intervalo_cessao_s, "yield": None,
                         "batch_route": self.rota_lote, "batch_removed_options": self._opcoes_retiradas_lote}
        self._modelo_ativo = identificar_modelo_ativo(
            pasta_pesos=self.pasta_pesos,
            motor_dll=self.motor_dll_lote,
            vagas=self.capacidade,
            contexto_max=self.contexto_max,
            rota_lote=self.rota_lote,
            gdn_mxfp4_modo=opcoes_troca["gdn_mxfp4"],
        )
        # Sem `kv_cache=` no argv, o motor do Glimmer usa FP8 e os do Qwen, BF16.
        self._modelo_ativo["kv_cache"] = opcoes_troca.get(
            "kv_cache", "fp8" if self._motor_nativo == "glimmer15" else "bf16")
        self.modelo = self._modelo_ativo["id"]
        midia_suportada = frozenset({"image", "pdf"} if self.imagem_linhas_max is not None else ())
        # O motor nativo do Mistral 5 não devolve os logits pelo protocolo do lote.
        max_logprobs = LOGPROBS_MAXIMO if self._motor_nativo != "mistral5" else 0
        extras_capacidades: dict = {}
        parametros = {"top_p", "top_k", "seed", "anti_loop", "ignore_eos", "cache_prompt"}
        if "http_features" in Capabilities.__dataclass_fields__:
            parametros.add('thinking_budget')
            recursos_http = {"anthropic_effort", "multiple_choices", "thinking_budget"}
            if max_logprobs > 0:
                recursos_http.add("chat_logprobs")
            if midia_suportada:
                if self._suporta_add_vision_id():
                    recursos_http.add("add_vision_id")
                if (_aceita_opcoes_midia(imagem_de_bytes) is not None
                        and _aceita_opcoes_midia(preparar_pdf) is not None):
                    recursos_http.add("media_options")
            extras_capacidades["thinking_history"] = True
            extras_capacidades["http_features"] = frozenset(recursos_http)
        self.capabilities = Capabilities(
            slots=self.capacidade, max_context=self.contexto_max,
            media=midia_suportada,
            parameters=frozenset(parametros),
            default_thinking=self.variaveis_template.get("enable_thinking") is not False,
            thinking_efforts=esforcos_do_modelo(self._modelo_ativo["ui_family"], self._formato_modelo()),
            max_media_tokens=self.imagem_linhas_max, raw_prompt=True,
            max_logprobs=max_logprobs, **extras_capacidades)
        esforco = self.variaveis_template.get("reasoning_effort")
        if esforco is not None and esforco not in self.capabilities.thinking_efforts:
            raise ValueError("variaveis_template: reasoning_effort %r outside %s"
                             % (esforco, "/".join(self.capabilities.thinking_efforts)))
        self._trava_gpu = (trava_gpu if trava_gpu is not None
                           else TravaGPU(identificador_posse=self.identificador_posse))
        self._garantir_trava()
        self._agendar_liberacao()

    # ------------------------------------------------------------------ interface Motor

    def model_metadata(self) -> dict:
        """Campos de modelo do `state()`, sem montar o estado inteiro.

        @return dict com `model`, `model_name`, `active_model` (cópia) e `max_context`, com os mesmos valores que
                `state()` devolve nessas chaves.
        @llmdoc Lido pelo servidor a cada pedido OpenAI e a cada
                `/v1/messages` com `model: "mk395"`. Os quatro valores são fixados no construtor, então a leitura não
                toma `_trava_estado` nem a condição do condutor, que `state` toma duas vezes.
        """
        return {"model": self.modelo, "model_name": self._modelo_ativo["name"],
                "active_model": dict(self._modelo_ativo), "max_context": self.contexto_max,
                "gdn_mxfp4": self._modelo_ativo["gdn_mxfp4"], "gdn_mxfp4_mode": self._modelo_ativo["gdn_mxfp4_mode"]}

    def count_tokens(self, request: dict) -> int:
        """Tokens exatos do prompt pelo tokenizador e template reais.

        @param request dict do contrato; só os campos que formam o prompt são lidos.
        @return int tamanho do prompt com `add_generation_prompt` e, na chamada forçada, o prefixo dela.
        @throws ValueError mensagens, histórico, ferramentas, escolha ou variáveis inválidos, ou erro do template;
                InvalidRequest `vision_missing` ou `media_exceeded` com imagem (`_exigir_visao`, como na geração).
        @llmdoc É a mesma `_tokenizar_pedido` da geração, então a contagem nunca anuncia um prompt que a geração
                recusaria por falta de visão ou por excesso de tokens de imagem.
        """
        return len(self._tokenizar_pedido(request)[0])

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Padrões oficiais de amostragem do modelo ativo quando omitidos no corpo da requisição HTTP.

        @param thinking verdadeiro quando a requisição inicia com raciocínio aberto.
        @return dict[str, float | int] dicionário novo com os defaults oficiais (`temperature`, `top_p` e `top_k`
                conforme a família do modelo ativo).
        @throws ValueError quando `thinking` não é booleano.
        @llmdoc Consultado por `llm_http_server.translators.read_sampling` apenas para campos omitidos pelo cliente,
                preservando integralmente qualquer valor explícito enviado na requisição.
        """
        if not isinstance(thinking, bool):
            raise ValueError("thinking must be a boolean, got %r" % (thinking,))
        return padroes_amostragem_do_modelo(self._formato_modelo())

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> ImagemPreparada | DocumentoPreparado:
        """Decodifica e prepara uma imagem ou um PDF escaneado do pedido no formato do modelo servido.

        @param media_item imagem ou PDF já conferido pelo servidor (incluindo `options` opcionais quando presentes).
        @param budget orçamento de mídia do pedido.
        @return ImagemPreparada, ou DocumentoPreparado num PDF; só com o cabeçalho lido quando o pedido é uma contagem.
        @throws ErroImagem imagem ou PDF que não pode ser lido; InvalidRequest acima dos limites.
        @llmdoc Repassa `media_item.options` apenas quando a função alvo de `visao` / `paginas_pdf` declara suporte a
                opções de mídia na assinatura.
        """
        opcoes = getattr(media_item, "options", None)
        if media_item.kind == "pdf":
            chave_pdf = _aceita_opcoes_midia(preparar_pdf)
            if chave_pdf is not None:
                return preparar_pdf(media_item, budget, self.formato_visao(), **{chave_pdf: opcoes})
            return preparar_pdf(media_item, budget, self.formato_visao())
        chave_img = _aceita_opcoes_midia(imagem_de_bytes)
        if chave_img is not None:
            return imagem_de_bytes(media_item.data, media_item.mime, budget.reserve, so_cabecalho=budget.count_only,
                                   formato=self.formato_visao(), **{chave_img: opcoes})
        return imagem_de_bytes(media_item.data, media_item.mime, budget.reserve, so_cabecalho=budget.count_only,
                               formato=self.formato_visao())

    def check_request(self, request: dict) -> None:
        """Confere orçamento de saída (clamp monotônico em `MAX_OUTPUT`) e contexto pela mesma preparação da geração, sem trava, troca nem residente.

        @param request dict do contrato.
        @return None quando o pedido cabe no motor.
        @throws InvalidRequest prompt mais `min(max_tokens, MAX_OUTPUT)` acima do contexto (`context_exceeded`);
                ValueError pedido malformado, ferramentas, escolha ou histórico inválidos, ou erro do template.
        @llmdoc É `_preparar_prompt` com o resultado guardado pela chave do pedido (`_chave_pedido`), para a geração
                do mesmo pedido não renderizar nem tokenizar de novo (`_prompt_do_pedido`); a recusa não guarda nada.
                Guarda no máximo PREPARADOS_MAXIMO prompts: o mais antigo sai primeiro. Não muda o estado do motor.
        """
        chave = _chave_pedido(request)
        prompt = self._preparar_prompt(request)
        with self._trava_preparados:
            self._preparados.pop(chave, None)
            self._preparados[chave] = prompt
            while len(self._preparados) > PREPARADOS_MAXIMO:
                del self._preparados[next(iter(self._preparados))]

    def start_engine(self) -> dict:
        """Abre, a pedido, a troca (sessão da DLL sobre o residente) do perfil de vagas carregado.

        @return dict `{"phase": "ready"}` com a troca pronta; `{"phase": "deferred", "reason"}` quando a fila da GPU
                pediu a bancada (a troca fica para o primeiro pedido); `{"phase": "failed", "error"}` quando a abertura
                falhou (o motor fica em `error`, como no primeiro pedido).
        @throws Nenhuma: falhas viram a fase devolvida e ficam em `state()`.
        @llmdoc Mesmo caminho do primeiro pedido, `_garantir_lote`: a requisição que chegar durante a abertura espera
                a mesma abertura. Conta como atividade: cancela a liberação por ociosidade antes e a reagenda no fim,
                então a trava da GPU e a troca seguem a política de sempre (`liberar_apos_ocioso_s` e a cessão do vigia).
                Chamada pelo servidor antes de atender e na rota `POST /api/motor/iniciar`; com a troca já aberta, volta
                `ready` sem abrir outra.
        """
        with self._trava_lote:
            self._ativas_lote += 1
            self._cancelar_temporizador()
        try:
            for _ in self._garantir_lote():
                pass
        except BancadaOcupada as erro:
            return {"phase": "deferred", "reason": str(erro)}
        except ErroResidente as erro:
            return {"phase": "failed", "error": str(erro)}
        finally:
            with self._trava_lote:
                self._ativas_lote -= 1
                if not self._ativas_lote:
                    self._agendar_liberacao()
        return {"phase": "ready"}

    def shut_down(self) -> dict | None:
        """Encerra a troca aberta (EOF do protocolo), devolve o canal ao residente e solta a trava da GPU.

        @return dict resposta final da troca, ou None sem sessão aberta.
        @throws ErroResidente troca terminou fora do contrato: a trava da GPU continua tomada, porque o estado da
                GPU é desconhecido; ela cai com o fim do processo do servidor.
        @llmdoc Nunca envia `encerrar`: o residente continua com os pesos. Para
                o vigia da cessão antes de liberar e fecha a sonda se ela tiver `fechar`, que é terminal: a troca nova
                pedida depois do `shut_down()` é recusada com BancadaOcupada e o motivo "queue probe closed". Recusa
                com ErroResidente se ainda houver vaga ocupada, salvo no serviço de vários modelos (`refazer_cota`)
                quando só restam vagas de pedidos cancelados: ali a troca é abandonada (`_descartar_lote`), porque quem
                descarrega o modelo para o residente logo em seguida, e a trava fica tomada até
                `soltar_trava_residente_parado`. Fecha as vistas do Engram (E16), se abertas, só depois de liberar a troca.
        """
        self._parar_vigia.set()
        fechar_sonda = getattr(self._sonda_fila, "fechar", None)
        if callable(fechar_sonda):
            fechar_sonda()
        with self._trava_lote:
            self._cancelar_temporizador()
            if (self.refazer_cota is not None and not self._ativas_lote
                    and self._condutor is not None and self._condutor.ocupadas()):
                self._trava_retida = True
                self._descartar_lote(self._condutor)
                self._fechar_preaquecimento()
                limpar_cache_imagens()
                return None
            try:
                final = self._liberar_lote()
            except ErroResidente:
                # Com requisição ou vaga em curso a troca continua aberta, e a liberação por ociosidade ainda vale.
                self._trava_retida = self._sessao_lote is None and not self._ativas_lote
                raise
            self._fechar_preaquecimento()
            self._soltar_trava()
            limpar_cache_imagens()
            return final

    def fechar_sessao_ociosa(self) -> bool:
        """Fecha a troca aberta sem desligar o motor: o próximo pedido abre outra, com a cota de memória refeita.

        @return bool Verdadeiro sem troca aberta no fim; falso com requisição, vaga ocupada ou abertura em curso.
        @throws ErroResidente troca que terminou fora do contrato (`_liberar_lote`).
        @llmdoc Para o coordenador, quando outro modelo vai entrar e este tinha a memória toda. O cache de prefixo da troca se
                perde.
        """
        with self._trava_lote:
            if (self._ativas_lote or self._trava_retida or self._abertura_lote is not None
                    or (self._condutor is not None and self._condutor.ocupadas())):
                return False
            self._cancelar_temporizador()
            self._liberar_lote()
            self._soltar_trava()
            return True

    @property
    def trava_retida(self) -> bool:
        """Diz se o motor, já encerrado, segura a trava até o residente parar (`shut_down`)."""
        return self._trava_retida

    def pending_work(self) -> str | None:
        """Diz o que o motor ainda faz sem pedido na fila (contrato `Engine.pending_work`).

        @return str | None "starting" com a troca abrindo; "finishing" com requisição ativa ou vaga ocupada de um pedido
                cancelado; None ocioso.
        @llmdoc A abertura segue sem a requisição que a pediu, e um `shut_down()` no meio dela deixaria a troca aberta num motor
                descartado. Quem segura a trava por mais de um segundo está fechando a troca, o que conta como "finishing":
                o roteador chama daqui com a trava dele, que os pedidos dos outros modelos esperam.
        """
        if not self._trava_lote.acquire(timeout=1.0):
            return "finishing"
        try:
            if self._abertura_lote is not None:
                return "starting"
            ocupado = self._ativas_lote > 0 or (self._condutor is not None and self._condutor.ocupadas() > 0)
            return "finishing" if ocupado else None
        finally:
            self._trava_lote.release()

    def soltar_trava_residente_parado(self) -> None:
        """Solta a trava da GPU de um motor já encerrado cujo residente terminou.

        @return None
        @llmdoc Só para quem confirmou a saída do processo do residente: com ele, some a dúvida sobre o estado da GPU que
                faz o `shut_down()` manter a trava. Sem efeito se ela já foi solta.
        """
        with self._trava_lote:
            self._soltar_trava()

    # ------------------------------------------------------------------ internos

    def _garantir_trava(self) -> None:
        """Toma a trava da bancada sem esperar, se ainda não estiver com este motor.

        @return None
        @throws ErroResidente bancada ocupada.
        @llmdoc Chamado ao ligar e antes de cada troca nova (depois de uma liberação por ociosidade).
        """
        self._trava_gpu.tomar()
        self._atualizar(detalhe={"gpu_lock": True})

    def _soltar_trava(self) -> None:
        """Solta a trava da bancada.

        @return None
        @llmdoc Só sem troca aberta: a troca usa a GPU do residente.
        """
        self._trava_gpu.soltar()
        self._trava_retida = False
        self._atualizar(detalhe={"gpu_lock": False})

    def _obter_tokenizador(self):
        """Tokenizador injetado ou o real do checkpoint, criado uma vez.

        @return objeto com ids_prompt, decodificar e eos.
        @throws os de TokenizadorCheckpoint ou TokenizadorTekkenCheckpoint.
        @llmdoc Criação tardia para o servidor subir sem `tokenizers` até o primeiro uso; detecta automaticamente
                checkpoints Mistral Tekken v15 (`tekken.json` sem `tokenizer.json`).
        """
        if self._tokenizador is None:
            pasta = Path(self.pasta_pesos)
            if self._motor_nativo == "glimmer15":
                self._tokenizador = TokenizadorGlimmer15Checkpoint(self.pasta_pesos, self.variaveis_template)
            elif (pasta / "tekken.json").is_file() and not (pasta / "tokenizer.json").is_file():
                self._tokenizador = TokenizadorTekkenCheckpoint(self.pasta_pesos, self.variaveis_template)
            else:
                self._tokenizador = TokenizadorCheckpoint(self.pasta_pesos, self.variaveis_template)
        return self._tokenizador

    def _suporta_add_vision_id(self) -> bool:
        """Diz se o modelo e o tokenizador carregados suportam numeração de imagens via `add_vision_id`.

        @return bool verdadeiro apenas em checkpoints Qwen cujo `chat_template` implementa `add_vision_id`; falso em
                `mistral5`, `glimmer15` e checkpoints Qwen sem suporte no template (como `qwen4-35b-a3b`).
        @llmdoc `TokenizadorTekkenCheckpoint` e `TokenizadorGlimmer15Checkpoint` não usam template Jinja e só consultam
                `enable_thinking` e `reasoning_effort`, nunca `add_vision_id`.
        """
        if self._formato_modelo() != "qwen":
            return False
        pasta_tok = getattr(self._tokenizador, "pasta_pesos", None)
        pasta = pasta_tok if isinstance(pasta_tok, str) and pasta_tok else self.pasta_pesos
        return template_suporta_add_vision_id(pasta, self._modelo_ativo.get("ui_family"))

    def _formato_modelo(self) -> str:
        """Formato de tags de raciocínio e chamadas de ferramenta do modelo (`"qwen"`, `"mistral"` ou `"glimmer"`).

        @return str `"glimmer"` para Muse Glimmer 1.5, `"mistral"` para Tekken v15 / Mistral 5, `"qwen"` nos demais.
        """
        tok = self._tokenizador
        if tok is not None and getattr(tok, "formato_ferramentas", None) in ("qwen", "mistral", "glimmer"):
            return str(tok.formato_ferramentas)
        if self._motor_nativo == "glimmer15":
            return "glimmer"
        if self._motor_nativo == "mistral5":
            return "mistral"
        if self.pasta_pesos and (Path(self.pasta_pesos) / "tekken.json").is_file() and not (
            Path(self.pasta_pesos) / "tokenizer.json"
        ).is_file():
            return "mistral"
        return "qwen"

    def _obter_transporte(self):
        """Transporte injetado ou o nativo do SO (`TransporteWin32` no Windows, `TransportePOSIX` no Linux).

        @return objeto com abrir_controle, abrir_pipes_troca, saida_disponivel e criar_secao_memoria.
        @llmdoc Criação tardia: o construtor não toca no residente.
        """
        if self._transporte is None:
            self._transporte = TransporteWin32() if os.name == "nt" else TransportePOSIX()
        return self._transporte

    def _atualizar(self, estado: str | None = None, detalhe: dict | None = None) -> None:
        """Atualiza o estado sob a trava.

        @param estado `idle` ou `error`, ou None para não mudar (os demais estados vêm das vagas, em `state`).
        @param detalhe campos a mesclar em `real_engine`, ou None.
        @return None
        @llmdoc Único ponto de escrita do estado.
        """
        with self._trava_estado:
            if estado is not None:
                self._estado = estado
            if detalhe is not None:
                self._detalhe.update(detalhe)

    def _marcar_erro(self, mensagem: str) -> None:
        """Põe o motor em `error` com a mensagem e ecoa a falha fatal no stderr do console.

        @param mensagem texto do erro.
        @return None
        @llmdoc O próximo pedido tenta de novo; a conferência de `estado` do residente recusa se ele contaminou. O eco em
                `sys.stderr` garante visibilidade imediata no console do `napkin serve` sem exigir inspeção manual
                dos logs em `dados/motor/trocas`.
        """
        self._atualizar("error", {"last_error": mensagem})
        try:
            print(f"napkin: engine exchange error: {mensagem}", file=sys.stderr, flush=True)
        except OSError:
            pass

    def _nova_sessao(self) -> SessaoTroca:
        """Cria e abre uma troca com a biblioteca e o argv do perfil de vagas.

        @return SessaoTroca aberta (pipes conectados, motor preparando).
        @throws ErroResidente/RuntimeError/OSError da abertura; a sessão parcial é fechada.
        @llmdoc Cada troca ganha um stderr novo em `diretorio_trocas`. Com a sonda da fila ligada (E17), troca nova só
                abre sem outro processo pedindo a GPU; com sinal, ou com a sonda em falha também na releitura imediata
                (`_consultar_sonda`), é BancadaOcupada (o motor segue `idle`, sem erro), a favor da fila.
        """
        if self._sonda_fila is not None:
            motivo = self._consultar_sonda()
            if motivo is not None:
                raise BancadaOcupada("bench yielded to the GPU queue: %s; real engine refused" % motivo)
            self._atualizar(detalhe={"yield": None})
        self._garantir_trava()
        self._trocas += 1
        ordinal_proc = _proximo_ordinal_troca_processo()
        sufixo_rotulo = (
            "%s-%d-%d" % (re.sub(r"[^A-Za-z0-9_.-]+", "_", self.identificador_posse), self._trocas, ordinal_proc)
            if self.identificador_posse
            else ("%d" % self._trocas if ordinal_proc == self._trocas else "%d-%d" % (self._trocas, ordinal_proc))
        )
        rotulo = "servidor-http-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), sufixo_rotulo)
        caminho = self.diretorio_trocas / rotulo / "stderr-HOST.bin"
        sessao = SessaoTroca(self._obter_transporte(), self.registro, self.motor_dll_lote, self.argv_lote, caminho,
                             rotulo, PRAZO_CONTROLE_S)
        self._atualizar(detalhe={"session": "preparing", "stderr": str(caminho)})
        try:
            sessao.abrir()
        except BaseException:
            sessao.fechar()
            self._atualizar(detalhe={"session": "absent"})
            raise
        estado_residente = sessao.respostas[0]
        self._atualizar(detalhe={"switch": sessao.troca, "contaminated": estado_residente.get("contaminado")})
        return sessao

    def _tokenizar_pedido(self, pedido: dict) -> tuple[list[int], PromptTokenizado | None, PreparedTools, bool]:
        """Valida ferramentas, imagens e mensagens e tokeniza o prompt, com o prefixo da chamada forçada.

        @param pedido dict do contrato.
        @return tuple (IDs, prompt tokenizado com imagens ou None sem elas, ferramentas validadas, `<think>` aberto).
        @throws ValueError pedido malformado, ID fora do vocabulário ou erro do template; InvalidRequest da
                `_exigir_visao`.
        @llmdoc Ponto único da contagem e da geração. A conclusão crua (`prompt` no pedido) não passa pelo template:
                texto tokenizado como veio, ou os próprios IDs.
        """
        tokenizador = self._obter_tokenizador()
        fmt_mod = self._formato_modelo()
        if fmt_mod == "glimmer":
            from ...tokenizer_glimmer15 import preparar_ferramentas_glimmer15
            preparo = preparar_ferramentas_glimmer15(pedido)
        else:
            preparo = prepare_tools(pedido, format_=fmt_mod)
        cru = pedido.get("prompt")
        if cru is not None:
            if isinstance(cru, str):
                return tokenizador.ids_texto(cru), None, preparo, False
            limite = tokenizador.tamanho_vocabulario()
            fora = next((i for i in cru if type(i) is not int or not 0 <= i < limite), None)
            if fora is not None:
                raise ValueError("prompt token id outside the vocabulary (0 to %d): %r" % (limite - 1, fora))
            if fmt_mod == "mistral":
                from .tokenizador_tekken import ID_IMG
                if ID_IMG in cru:
                    raise ValueError("prompt token id %d is an image token, and a raw prompt has no images" % ID_IMG)
            elif fmt_mod == "glimmer":
                from ...tokenizer_glimmer15 import ID_PATCH, ID_VIDEO
                midia_cru = next((i for i in cru if i in (ID_PATCH, ID_VIDEO)), None)
                if midia_cru is not None:
                    raise ValueError("prompt token id %d is a media token, and a raw prompt has no media" % midia_cru)
            return list(cru), None, preparo, False
        orcamento_raciocinio = _validar_orcamento_raciocinio(pedido)
        variaveis = variaveis_da_geracao(pedido.get("template_variables"), preparo, orcamento_raciocinio)
        opcoes = {"variaveis_template": variaveis, "ferramentas": preparo.tools, "prefixo_resposta": preparo.prefix}
        raciocinio = tokenizador.raciocinio_ligado(variaveis)
        if not tem_imagens(pedido):
            return tokenizador.ids_prompt(mensagens_chatml(pedido), **opcoes), None, preparo, raciocinio
        self._exigir_visao(tokens_imagem_do_pedido(pedido, formato=self.formato_visao()))
        tokenizado = tokenizador.preparar_prompt(mensagens_chatml(pedido), **opcoes)
        if tokenizado.imagens:
            self._exigir_visao(sum(item.imagem.tokens for item in tokenizado.imagens))
        return tokenizado.ids, tokenizado, preparo, raciocinio

    def _preparar_prompt(self, pedido: dict) -> _PromptPreparado:
        """Valida o pedido, tokeniza o prompt e confere orçamento de saída e contexto, sem tocar no residente.

        @param pedido dict do contrato.
        @return _PromptPreparado ids, limite de saída, plano da base 0, paradas, raciocínio aberto e ferramentas.
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos, prompt vazio ou erro do
                template; InvalidRequest prompt mais `min(max_tokens, MAX_OUTPUT)` acima do contexto
                (`context_exceeded` em `output_budget`).
        @llmdoc Ponto único das recusas que só dependem do tamanho do prompt: usado por `check_request` (antes da
                fila e da resposta HTTP) e por `generate` (antes do `start`, pelo `_prompt_do_pedido`, só quando a
                conferência não guardou o prompt do mesmo pedido). Preferências de raciocínio, se presentes,
                valem apenas para este prompt; a chamada forçada as desliga (`variaveis_da_geracao`), e o prefixo
                dela entra no prompt tokenizado. O plano é o da base 0, usado só pelo pré-aquecimento do Engram:
                a base e o plano efetivos saem da admissão no condutor. A recusa de contexto
                cita o contexto por vaga e o número de vagas. As
                ferramentas preparadas são as deste pedido e voltam no próprio `_PromptPreparado`, sem passar por
                estado do motor, o que vale igual para cada vaga do lote.
        """
        maximo = pedido.get("max_tokens")
        paradas = pedido.get("stop") or []
        if maximo is not None and (not isinstance(maximo, int) or isinstance(maximo, bool) or maximo < 1):
            raise ValueError("max_tokens must be an integer >= 1")
        if not isinstance(paradas, list) or not all(isinstance(p, str) for p in paradas):
            raise ValueError("stop sequences must be a list of strings")
        ids, tokenizado, preparo, raciocinio = self._tokenizar_pedido(pedido)
        if not ids:
            raise ValueError("empty prompt" if pedido.get("prompt") is not None
                             else "empty prompt after the chat template")
        plano = [n for _posicao, n in plano_prefill_reaproveitado(len(ids), 0, self.pedaco_lote,
                                                                  self._motor_nativo == "mistral5")]
        try:
            limite = output_budget(len(ids), maximo, self.capabilities)
        except InvalidRequest as recusa:
            if self.capacidade == 1 or recusa.refusal != REFUSAL_CONTEXT_EXCEEDED:
                raise
            raise InvalidRequest(REFUSAL_CONTEXT_EXCEEDED, "%s (per-slot context of %d tokens with %d slots)"
                                 % (recusa, self.contexto_max, self.capacidade),
                                 tokens_needed=recusa.tokens_needed) from recusa
        anti_loop = pedido.get("anti_loop") is not False
        thinking_budget = _validar_orcamento_raciocinio(pedido)
        temp_bruta = pedido.get("temperature")
        temperatura = (float(temp_bruta)
                       if isinstance(temp_bruta, (int, float)) and not isinstance(temp_bruta, bool)
                       and float(temp_bruta) >= TEMPERATURA_MINIMA_ESTOCASTICA
                       else 0.0)
        if temperatura > 100.0:
            raise ValueError("temperature above the engine limit (100): %r" % (temp_bruta,))
        top_p_bruto = pedido.get("top_p")
        if top_p_bruto is not None:
            if isinstance(top_p_bruto, bool) or not isinstance(top_p_bruto, (int, float)):
                raise ValueError("top_p must be a number between 0 and 1: %r" % (top_p_bruto,))
            try:
                top_p_f = float(top_p_bruto)
            except OverflowError:
                top_p_f = math.inf
            if not math.isfinite(top_p_f) or not (0.0 <= top_p_f <= 1.0):
                raise ValueError("top_p must be a number between 0 and 1: %r" % (top_p_bruto,))
            if top_p_f < TOP_P_MINIMO_ESTOCASTICO:
                temperatura = 0.0
                top_p = 1.0
            else:
                top_p = top_p_f + 0.0
        else:
            top_p = 1.0
        top_k_bruto = pedido.get("top_k")
        if top_k_bruto is not None:
            if isinstance(top_k_bruto, bool) or not isinstance(top_k_bruto, int) or not (0 <= top_k_bruto <= 0xFFFFFFFF):
                raise ValueError("top_k must be an integer between 0 and 4294967295: %r" % (top_k_bruto,))
            top_k = top_k_bruto
        else:
            top_k = 0
        seed_bruta = pedido.get("seed")
        if temperatura >= TEMPERATURA_MINIMA_ESTOCASTICA:
            if isinstance(seed_bruta, int) and not isinstance(seed_bruta, bool):
                seed = int(seed_bruta) & ((1 << 64) - 1)
            else:
                seed = secrets.randbits(64)
        else:
            seed = None
        opcoes_lote = {"cru": pedido.get("prompt") is not None, "ignorar_eos": pedido.get("ignore_eos") is True,
                       "usar_prefixo": pedido.get("cache_prompt") is not False, "logprobs": pedido.get("logprobs")}
        if tokenizado is not None:
            return _PromptPreparado(ids=ids, maximo=limite, plano=plano, paradas=paradas,
                                    raciocinio=raciocinio, preparo=preparo,
                                    imagens=tokenizado.imagens, chave=chave_identidade(ids, tokenizado.imagens),
                                    anti_loop=anti_loop, thinking_budget=thinking_budget,
                                    temperatura=temperatura, top_p=top_p, top_k=top_k, seed=seed, **opcoes_lote)
        return _PromptPreparado(ids=ids, maximo=limite, plano=plano, paradas=paradas,
                                raciocinio=raciocinio, preparo=preparo,
                                anti_loop=anti_loop, thinking_budget=thinking_budget,
                                temperatura=temperatura, top_p=top_p, top_k=top_k, seed=seed, **opcoes_lote)

    def _exigir_visao(self, tokens_imagem: int) -> None:
        """Recusa o pedido com imagem quando esta configuração do motor não lê imagem ou não cabe tantas.

        @param tokens_imagem tokens `<|image_pad|>` do prompt (soma das imagens).
        @return None quando o argv da troca traz `imagem_linhas_max=<N>` e as imagens cabem em N.
        @throws InvalidRequest `vision_missing` com o argv da troca sem `imagem_linhas_max`; `media_exceeded` com mais
                de N tokens de imagem.
        @llmdoc A capacidade vem do argv que o servidor monta (`protocolo_lote.linhas_imagem_max`), conhecida antes de
                abrir a troca: o pedido que a troca recusaria nunca chega a ela. A imagem nunca é descartada em
                silêncio.
        """
        if self.imagem_linhas_max is None:
            raise InvalidRequest(REFUSAL_VISION_MISSING, "the loaded engine profile has no vision support (its argv "
                                                       "has no imagem_linhas_max); images are not supported yet")
        if tokens_imagem > self.imagem_linhas_max:
            raise InvalidRequest(REFUSAL_MEDIA_EXCEEDED, "the images of this request take %d tokens, above the "
                                                         "engine limit of %d image tokens per request; send fewer or "
                                                         "smaller images" % (tokens_imagem, self.imagem_linhas_max))

    def formato_visao(self) -> str:
        """Formato de pré-processamento de imagem do modelo servido (`"vit_g14"`, `"pixtral"` ou `"qwen"`).

        @return str `"vit_g14"`, `"pixtral"` ou `"qwen"`.
        @llmdoc Consultado por `prepare_media` e por `_tokenizar_pedido`.
        """
        if self._motor_nativo == "glimmer15":
            return "vit_g14"
        return "pixtral" if self._formato_modelo() == "mistral" else "qwen"

    def _publicar_imagens(self, prompt: _PromptPreparado, base: int) -> tuple[SecaoMemoria | None, tuple]:
        """Põe os pixels das imagens fora da base numa seção de memória compartilhada e monta as linhas `imagem`.

        @param prompt prompt preparado com imagens.
        @param base base efetiva da sequência (a da admissão ou a da readmissão).
        @return tuple (seção criada, que o condutor fecha depois das linhas `imagem`, ou None quando todas as imagens
                estão inteiras antes da base; `ImagemLinha` de cada imagem, em ordem de slot).
        @throws ErroPublicacaoImagens o transporte recusou criar ou mapear a seção, ou faltou memória ao montar o BF16:
                erro só da requisição.
        @llmdoc Chamada pela thread da requisição (`conduzir_sequencia`, item `publicar`) depois da admissão, com a
                base que a admissão escolheu, e de novo com base 0 se o `entrar` pela árvore Radix for recusado. A
                imagem que termina inteira antes da base vai com a fonte `prefixo`, sem pixels: o KV dela já está no
                prefixo reaproveitado, a torre não roda para ela e o BF16 dela nem é montado. As demais vão em BF16
                (`ImagemPreparada.bytes_bf16`, o que a Conv3d da torre recebe), com a fonte `pixels <seção>
                <deslocamento> <bytes>`. Grade do LLM (depois da fusão 2×2) e hash de 64 bits. Nome único por processo
                e por publicação.
        """
        fora = [item for item in prompt.imagens if not (base and item.fim <= base)]
        try:
            partes = [item.imagem.bytes_bf16() for item in fora]
            secao = None
            if partes:
                with self._trava_lote:
                    self._secoes_imagem += 1
                ordinal = _proximo_ordinal_secao_processo()
                prefixo_secao = "Local\\mk395-visao" if os.name == "nt" else "mk395-visao"
                secao = self._obter_transporte().criar_secao_memoria(
                    "%s-%d-%d" % (prefixo_secao, os.getpid(), ordinal), partes)
        except Exception as erro:
            raise ErroPublicacaoImagens("could not publish the image pixels for the engine: %s"
                                        % texto_falha(erro)) from erro
        fontes = {id(item): "pixels %s %d %d" % (secao.nome, deslocamento, len(parte))
                  for item, deslocamento, parte in zip(fora, secao.deslocamentos if secao else (), partes)}
        imagens = tuple(ImagemLinha(item.inicio, *item.imagem.grade_llm, item.imagem.hash_inteiro,
                                    fontes.get(id(item), FONTE_IMAGEM_PREFIXO),
                                    comprimento=item.comprimento)
                        for item in prompt.imagens)
        return secao, imagens

    def _prompt_do_pedido(self, pedido: dict) -> _PromptPreparado:
        """Prompt da geração: o guardado pela conferência prévia do mesmo pedido, ou preparado agora.

        @param pedido dict do contrato.
        @return _PromptPreparado o mesmo que `_preparar_prompt(pedido)` devolveria.
        @throws os de `_preparar_prompt`, só quando não há prompt guardado para a chave do pedido.
        @llmdoc A entrada sai do guarda na leitura: cada prompt guardado serve a uma geração só. `_preparar_prompt`
                depende só do pedido e da configuração fixada no construtor (vagas, plano, contexto, variáveis
                do template), e a chave é a forma exata do pedido, então o prompt guardado é o que a preparação daria
                agora. Pedido sem conferência prévia, conferido com outra forma ou já fora do guarda é preparado como
                antes.
        """
        chave = _chave_pedido(pedido)
        with self._trava_preparados:
            prompt = self._preparados.pop(chave, None)
        return prompt if prompt is not None else self._preparar_prompt(pedido)

    def _obter_preaquecimento(self) -> PreaquecimentoEngram | None:
        """Pré-aquecimento Engram do motor (mapa da tabela e vistas dos shards), aberto uma vez.

        @return PreaquecimentoEngram | None None com o pré-aquecimento desligado por uma falha de abertura.
        @llmdoc Criação tardia, na primeira requisição que precisa (E16). Mapa fora do contrato da `TabelaPLE` ou vista
                recusada desliga o pré-aquecimento até o fim do processo, com um aviso no stderr: o motor lê as mesmas
                linhas sozinho, e a requisição segue. Só chamado nos modelos com Engram. No lote, várias threads HTTP
                podem chegar juntas: a criação fica sob uma trava própria (não a do estado, para `state()` não esperar a
                leitura dos cabeçalhos), e as vistas são compartilhadas por todas as vagas.
        """
        with self._trava_preaquecimento:
            if self._preaquece_engram and self._preaquecimento_engram is None:
                try:
                    self._preaquecimento_engram = PreaquecimentoEngram(self.pasta_pesos)
                except Exception as erro:
                    self._preaquece_engram = False
                    print("napkin: Engram prewarm is off because the table cannot be opened (%s); long new prompts may "
                          "start slower" % texto_falha(erro), file=sys.stderr, flush=True)
            return self._preaquecimento_engram

    def _disparar_preaquecimento_tabela_fundo(self) -> None:
        """Dispara o aquecimento sequencial em segundo plano da tabela Engram inteira se sobrar RAM física suficiente.

        @return None
        @llmdoc Chamado logo após a sessão do lote ficar pronta (pesos, BOs XRT e arenas já alocados). Consulta a RAM
                física livre real (`memoria_host_livre()`) e só aquece a tabela quando couber inteira com >= 12 GiB de
                margem livre; cede o NVMe sempre que houver requisição ativa (`self._ativas_lote > 0`). Qualquer falha
                de consulta ou E/S é puramente consultiva e nunca afeta a prontidão da sessão.
        """
        if not self._preaquece_engram:
            return
        try:
            from .preaquecimento_engram import aquecimento_tabela_habilitado_env
            if not aquecimento_tabela_habilitado_env():
                return
            from ...plataforma import memoria_host_livre
            ram_livre = int(memoria_host_livre())
            aquecedor = self._obter_preaquecimento()
            if aquecedor is None:
                return
            fn = getattr(aquecedor, "iniciar_aquecimento_tabela_em_fundo", None)
            if callable(fn):
                fn(ram_livre_bytes=ram_livre, esta_ocupado=lambda: self._ativas_lote > 0)
        except Exception as erro:
            print("napkin: background Engram table warmup skipped (%s)" % texto_falha(erro),
                  file=sys.stderr, flush=True)

    def _fechar_preaquecimento(self) -> None:
        """Fecha as vistas do pré-aquecimento Engram, se abertas.

        @return None
        @llmdoc Chamado por `shut_down`, sem requisição em curso. A próxima requisição atendida reabre as vistas; com
                a sonda fechada pelo `shut_down()`, não há próxima requisição atendida (a troca nova é recusada com
                "queue probe closed").
        """
        with self._trava_preaquecimento:
            preaquecimento, self._preaquecimento_engram = self._preaquecimento_engram, None
        if preaquecimento is not None:
            preaquecimento.fechar()

    def _cancelar_temporizador(self) -> None:
        """Cancela a liberação por ociosidade agendada.

        @return None
        @llmdoc Chamado no início de cada requisição.
        """
        if self._temporizador is not None:
            self._temporizador.cancel()
            self._temporizador = None

    def _agendar_liberacao(self) -> None:
        """Agenda a liberação da troca, do canal e da trava da GPU depois de `liberar_apos_ocioso_s`.

        @return None
        @llmdoc Agenda quando há troca aberta ou trava tomada; liberado, o canal volta ao residente e a bancada à
                triagem, e a próxima requisição toma a trava de novo sem esperar. Com política de ociosidade, também
                publica o valor vigente no estado e liga o vigia da cessão (idempotente).
        """
        if self.liberar_apos_ocioso_s is None:
            return
        self._atualizar(detalhe={"release_after_idle_s": self.liberar_apos_ocioso_s})
        self._iniciar_vigia()
        if self._sessao_lote is None and not self._trava_gpu.tomada:
            return
        self._temporizador = threading.Timer(self.liberar_apos_ocioso_s, self._liberar_se_ocioso)
        self._temporizador.daemon = True
        self._temporizador.start()

    def _liberar_se_ocioso(self) -> None:
        """Libera troca e trava da GPU se nenhuma requisição estiver em curso.

        @return None
        @llmdoc Falha da liberação não sobe (não há quem a receba numa thread de temporizador): `_liberar_lote` já a
                registrou em `state()`, e a trava da GPU continua tomada porque o estado da GPU é desconhecido. Só
                libera sem requisição nem vaga ocupada: a última requisição a sair reagenda; a vaga de uma sequência
                cancelada, que o condutor ainda conclui sem requisição nenhuma, reagenda aqui mesmo. A trava retida pelo
                `shut_down` não sai por aqui: o temporizador pode já ter disparado quando ele começa.
        """
        with self._trava_lote:
            if self._ativas_lote or self._trava_retida:
                return
            if self._condutor is not None and self._condutor.ocupadas():
                self._agendar_liberacao()
                return
            try:
                self._temporizador = None
                self._liberar_lote()
                self._soltar_trava()
            except ErroResidente:
                return

    # ------------------------------------------------------------------ cessão à fila da GPU (E17)

    def _consultar_sonda(self) -> str | None:
        """Pergunta à sonda da fila se a bancada precisa da GPU.

        @return str|None motivo da cessão (inclusive a falha da sonda repetida, que conta como pedido) ou None.
        @llmdoc Uma falha da sonda (ErroSonda) é relida uma vez, na hora e sem espera: se a releitura responde, vale a
                resposta dela (motivo ou None), porque a falha isolada de uma chamada não diz que a fila pede a GPU.
                A sonda fechada pelo `shut_down()` (ErroSondaFechada) não é relida, porque não volta a responder.
                Falha também na releitura não é silenciosa: vira motivo explícito com os erros, fica em
                `real_engine.yield` e faz a sessão ceder (ou recusa a troca nova), porque fechar a sessão nunca muda
                bits e só custa o preparo da próxima troca, enquanto segurar a GPU com a fila pedindo derruba a
                rodada dela. Exceção que não é ErroSonda sobe: no vigia ela vira cessão por `_tique_vigia`.
        """
        try:
            return self._sonda_fila()
        except ErroSondaFechada as fechada:
            return "queue probe closed (%s)" % (fechada,)
        except ErroSonda as primeira:
            try:
                return self._sonda_fila()
            except ErroSonda as releitura:
                return "queue probe failed twice in a row (%s; reread: %s)" % (primeira, releitura)

    def _iniciar_vigia(self) -> None:
        """Liga o vigia da cessão, se configurado e ainda não ligado.

        @return None
        @llmdoc Thread daemon, uma por motor; para com `shut_down()`.
        """
        if self.intervalo_cessao_s is None or self._vigia is not None or self._parar_vigia.is_set():
            return
        self._vigia = threading.Thread(target=self._vigiar, name="mk395-vigia-cessao", daemon=True)
        self._vigia.start()

    def _vigiar(self) -> None:
        """Laço do vigia: a cada `intervalo_cessao_s`, cede a sessão ociosa se a bancada pedir.

        @return None
        @llmdoc Nunca levanta: cada tique passa por `_tique_vigia`, que segura qualquer exceção, e a falha da
                liberação já fica registrada em `state()` por `_liberar_lote`.
        """
        while not self._parar_vigia.wait(self.intervalo_cessao_s):
            self._tique_vigia()

    def _tique_vigia(self) -> str | None:
        """Um tique do vigia: cede se preciso e, com exceção inesperada, cede pela falha e a registra no estado.

        @return str|None motivo da cessão feita, ou None quando nada mudou.
        @llmdoc Exceção que não é tratada por `_ceder_se_preciso` (por exemplo UnicodeDecodeError ou PermissionError
                da leitura direta da fila no Linux, que não viram ErroSonda) conta como falha da sonda: o tique
                cede com o motivo "vigia da cessão falhou (...)", sem consultar a sonda de novo, e a descrição vai
                para `real_engine.last_error`. Se a cessão forçada também levantar, as duas descrições ficam em
                `real_engine.last_error` e o vigia segue no próximo tique. A thread do vigia nunca morre por isso.
        """
        try:
            return self._ceder_se_preciso()
        except Exception as erro:
            descricao = "yield watcher failed (%s: %s)" % (type(erro).__name__, erro)
        try:
            motivo = self._ceder_se_preciso(motivo_imposto=descricao)
        except Exception as segunda:
            self._atualizar(detalhe={"last_error": "%s; forced yield failed (%s: %s)"
                                                    % (descricao, type(segunda).__name__, segunda)})
            return None
        self._atualizar(detalhe={"last_error": descricao})
        return motivo

    def _ceder_se_preciso(self, motivo_imposto: str | None = None) -> str | None:
        """Fecha a troca e solta a trava quando a fila da GPU pede, ou o motor saiu sozinho, e nenhuma vaga está ocupada.

        @param motivo_imposto motivo já decidido por quem chama (falha do vigia); com ele a sonda não é consultada.
        @return str|None motivo da cessão feita, ou None quando nada mudou.
        @llmdoc Sem troca nem trava não consulta nada. Com requisição em curso, abertura da troca em andamento ou vaga
                ocupada (`CondutorLote.ocupadas()`, que conta também a vaga que ainda conclui o protocolo), a cessão
                espera o próximo tique; a trava retida pelo `shut_down` não é cedida. A sonda roda fora da trava do lote, para não segurar requisições. Motor que
                saiu entre requisições é liberado também, para o erro aparecer em `state()` sem esperar o próximo
                pedido. A cessão publica `real_engine.yield`.
        """
        sessao = self._sessao_lote
        if sessao is None and not self._trava_gpu.tomada:
            return None
        motivo = motivo_imposto
        if motivo is None and sessao is not None and sessao.motor_saiu():
            motivo = "engine exited between requests"
        if motivo is None:
            motivo = self._consultar_sonda()
        if motivo is None:
            return None
        with self._trava_lote:
            if (self._ativas_lote or self._trava_retida or self._abertura_lote is not None
                    or (self._condutor is not None and self._condutor.ocupadas())):
                return None
            try:
                self._cancelar_temporizador()
                self._liberar_lote()
                self._soltar_trava()
            except ErroResidente:
                return None
        self._atualizar(detalhe={"yield": {"reason": motivo, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}})
        return motivo

    # ------------------------------------------------------------------ troca e vagas

    def _iniciar_perfil_lote(self, perfis: dict) -> None:
        """Confere o perfil de vagas escolhido e monta o argv da troca.

        @param perfis `perfis_vagas` já conferido na forma.
        @return None
        @throws ValueError perfil ausente, argv do manifesto recusado por `opcoes_argv_serve`, rota sem 2048, argv da
                troca recusado por `argv_troca_lote`, ou manifesto sem `contexto=` ou com ele fora de
                CONTEXTOS_PERFIL_LOTE; OSError biblioteca do motor (`motor_dll`) ausente ou manifesto ilegível.
        @llmdoc O `contexto_max` (T por vaga, admissão e estado) é o `contexto=` do argv da troca, o mesmo com que o
                motor roda.
        """
        if str(self.capacidade) not in perfis:
            raise ValueError("vagas=%d requires the profile \"%d\" in perfis_vagas" % (self.capacidade, self.capacidade))
        perfil = perfis[str(self.capacidade)]
        if not Path(perfil["motor_dll"]).is_file():
            raise OSError("motor_dll of profile \"%d\" missing: %s" % (self.capacidade, perfil["motor_dll"]))
        base = argv_de_manifesto(perfil["manifesto_referencia"])
        opcoes = opcoes_argv_serve(base)
        self._motor_nativo = perfil.get("motor_nativo")
        if self._motor_nativo == "mistral5":
            self.argv_lote = argv_troca_lote(base, self.capacidade, perfil["lote_rota"], kv_cache=perfil["kv_cache"])
            self.pedaco_lote = perfil["lote_pedaco_M8B"]
        elif self._motor_nativo == "glimmer15":
            self.argv_lote = argv_troca_lote(base, self.capacidade, perfil["lote_rota"], perfil["lote_pedaco_M8B"],
                                             dflash2_pesos=perfil.get("dflash2_pesos"),
                                             lote_kv_paginas=perfil.get("lote_kv_paginas"),
                                             kv_cache=perfil.get("kv_cache"))
            self.pedaco_lote = perfil["lote_pedaco_M8B"]
        else:
            if opcoes.get("prefill_grande") != str(BLOCO_EXTERNO):
                raise ValueError("batch profile manifest requires prefill_grande=2048")
            self.argv_lote = argv_troca_lote(base, self.capacidade, perfil["lote_rota"], perfil["lote_pedaco_M8B"],
                                             dflash2_pesos=perfil.get("dflash2_pesos"),
                                             lote_kv_paginas=perfil.get("lote_kv_paginas"),
                                             kv_cache=perfil.get("kv_cache"),
                                             yarn_fator=perfil.get("yarn_fator"),
                                             kv_preguicoso=bool(perfil.get("kv_preguicoso")))
            self.pedaco_lote = pedaco_M8B(opcoes_argv(self.argv_lote))
        if perfil.get("quente_linhas") is not None and self._motor_nativo not in ("mistral5", "glimmer15"):
            self.argv_lote = _definir_opcao_argv(self.argv_lote, "quente_linhas", str(int(perfil["quente_linhas"])))
        orc_gpu_efetivo = (self.orcamento_gpu_mb if self.orcamento_gpu_mb is not None
                           else perfil.get("orcamento_gpu_mb"))
        if orc_gpu_efetivo is not None:
            self.orcamento_gpu_mb = _validar_orcamento_gpu_mb(orc_gpu_efetivo, "orcamento_gpu_mb")
            self.argv_lote = _definir_opcao_argv(self.argv_lote, "orcamento_gpu_mb", str(self.orcamento_gpu_mb))
        orc_ram_efetivo = (self.orcamento_ram_gb if self.orcamento_ram_gb is not None
                           else perfil.get("orcamento_ram_gb"))
        if orc_ram_efetivo is not None:
            self.orcamento_ram_gb = _validar_orcamento_ram_gb(orc_ram_efetivo, "orcamento_ram_gb")
            texto_ram = (str(int(self.orcamento_ram_gb)) if float(self.orcamento_ram_gb).is_integer()
                         else f"{self.orcamento_ram_gb:g}")
            self.argv_lote = _definir_opcao_argv(self.argv_lote, "orcamento_ram_gb", texto_ram)
        multi_efetivo = (self.multi_residente if self.multi_residente is not None
                         else perfil.get("multi_residente"))
        if multi_efetivo is not None:
            self.multi_residente = _validar_multi_residente(multi_efetivo, "multi_residente")
            self.argv_lote = _definir_opcao_argv(self.argv_lote, "multi_residente",
                                                 "1" if self.multi_residente else "0")
        self.imagem_linhas_max = linhas_imagem_max(self.argv_lote)
        self.motor_dll_lote = perfil["motor_dll"]
        self.rota_lote = perfil["lote_rota"]
        self._opcoes_retiradas_lote = [a for a in base[1:] if a not in self.argv_lote]
        contexto = opcoes_argv(self.argv_lote).get("contexto")
        if contexto is None:
            raise ValueError("profile \"%d\" manifest without contexto=: the per-slot T comes only from it" % self.capacidade)
        if not contexto.isdecimal() or int(contexto) not in CONTEXTOS_PERFIL_LOTE:
            raise ValueError("contexto=%s of profile \"%d\" manifest outside %s"
                             % (contexto, self.capacidade, ", ".join(map(str, CONTEXTOS_PERFIL_LOTE))))
        self.contexto_max = int(contexto)

    def state(self) -> dict:
        """Estado instantâneo do motor, pela telemetria do condutor, seguro para outra thread.

        @return dict do contrato com `engine_version`, `slots`, `max_context` por vaga, `sequences` (as vagas ocupadas), `batch`,
                `real_engine` (sessão ausente, preparando ou pronta, troca, PID do residente, contaminação vista, último
                erro, política de ociosidade, intervalo do vigia e última cessão) e `prefix_cache`, com
                `saved_position` (a maior entre as vagas), `positions_per_slot` e os contadores das trocas encerradas
                somados aos do condutor vivo.
        @llmdoc Sem condutor (antes da primeira troca ou depois de liberar), as listas vêm vazias e as posições por
                vaga, zeradas. `queued` durante a abertura da troca e `error` depois de uma falha sem sequência em curso.
                `prefix_cache` traz também `radix_nodes` (nós vivos da ArvorePrefixoRadix do condutor; 0 sem condutor),
                `radix_cross_slot_reuses` (somado entre trocas), `mode` (`slot`) e `origin` (a chave do
                perfil que ligou o cache), lidos pelo cartão do painel.
        """
        condutor = self._condutor
        retrato = condutor.telemetria() if condutor is not None else {"sequences": [], "batch": None}
        estado = estado_de_lote(retrato, None, self.contexto_max, self.modelo)
        estado["engine_version"] = VERSAO_MOTOR
        estado["model_name"] = self._modelo_ativo["name"]
        estado["active_model"] = dict(self._modelo_ativo)
        estado["gdn_mxfp4"] = self._modelo_ativo["gdn_mxfp4"]
        estado["gdn_mxfp4_mode"] = self._modelo_ativo["gdn_mxfp4_mode"]
        estado["slots"] = self.capacidade
        with self._trava_estado:
            if not retrato["sequences"]:
                if self._abertura_lote is not None:
                    estado["state"] = "queued"
                elif self._estado == "error":
                    estado["state"] = "error"
            estado["real_engine"] = dict(self._detalhe)
            acumulado = dict(self._prefixo_lote_acumulado)
        vivo = condutor.telemetria_prefixo() if condutor is not None else None
        posicoes = vivo["positions_per_slot"] if vivo is not None else [0] * self.capacidade
        cache = {"available": True, "reason": None, "saved_position": max(posicoes)}
        for chave in ("reuses", "reused_tokens", "invalidations"):
            cache[chave] = acumulado[chave] + (vivo[chave] if vivo is not None else 0)
        cache["radix_cross_slot_reuses"] = (acumulado["radix_cross_slot_reuses"]
                                            + (vivo["radix_cross_slot_reuses"] if vivo else 0))
        ultimo = vivo["last_invalidation_reason"] if vivo is not None else None
        cache["last_invalidation_reason"] = ultimo if ultimo is not None else acumulado["last_invalidation_reason"]
        cache["positions_per_slot"] = posicoes
        cache["radix_nodes"] = vivo["radix_nodes"] if vivo is not None else 0
        cache["mode"] = "slot"
        cache["origin"] = "perfis_vagas.%d.%s=%s" % (self.capacidade, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA)
        estado["prefix_cache"] = cache
        return estado

    def _acumular_prefixo_lote(self, condutor, motivo: str) -> None:
        """Esquece os prefixos de um condutor que sai de cena e soma os contadores dele aos das trocas anteriores.

        @param condutor condutor que deixa de ser o vivo (None não faz nada).
        @param motivo motivo das invalidações dos prefixos que ainda estavam guardados (`fim_troca`, `erro`).
        @return None
        @llmdoc Chamado quando o condutor deixa `self._condutor` (`_liberar_lote`, `_descartar_lote`): o KV dos
                prefixos morre com a troca.
        """
        if condutor is None:
            return
        condutor.esquecer_prefixos(motivo)
        final = condutor.telemetria_prefixo()
        with self._trava_estado:
            acumulado = self._prefixo_lote_acumulado
            for chave in ("reuses", "reused_tokens", "invalidations",
                          "radix_cross_slot_reuses"):
                acumulado[chave] += final[chave]
            if final["last_invalidation_reason"] is not None:
                acumulado["last_invalidation_reason"] = final["last_invalidation_reason"]

    def generate(self, request: dict) -> Iterator[dict]:
        """Atende um pedido numa vaga e devolve os eventos em fluxo.

        @param request dict do contrato.
        @return Iterator[dict] inicio, fase lendo (com sinais durante a abertura da troca), fase gerando, raciocinio,
                texto, chamada e fim; ou erro como último.
        @throws Nenhuma: falhas viram evento `error`.
        @llmdoc Ferramentas (E21): os eventos da vaga passam por `parse_events` com o `preparo` desta requisição
                (interpretador, chamadas e diagnóstico novos a cada pedido, nada compartilhado entre vagas); o `end`
                que sai do envoltório (motivo `tool_call`, `tool_diagnostics`) é o que recebe as métricas do
                stderr e o `real_engine`. A chamada forçada já desligou o raciocínio no `_preparar_prompt`
                (`variaveis_da_geracao`), então o envoltório nunca recusa a combinação prefixo com `<think>` aberto.
                InvalidRequest antes do `start` sai como `error` com `invalid_request` verdadeiro. Fechar o
                gerador no meio pede ao condutor o encerramento da vaga, que conclui o protocolo dela em segundo
                plano. A recusa limpa da vaga (`recusado_seq` ou `recusado`) sai como `RecusaMotor` (400
                `engine_refusal`) só desta requisição, e a troca segue; a ErroSequenciaLote (pré-aquecimento da
                readmissão, ou recusa de uma linha `imagem` por defeito do servidor, como a seção que o
                residente não abre ou o CRC diferente) e a ErroPublicacaoImagens (seção de memória dos pixels) viram
                `erro` só desta requisição, também com a troca seguindo e sem pôr o motor em `erro`. Com imagem, os
                pixels são publicados depois da admissão, para a base que ela escolheu (`_publicar_imagens`, pela
                `conduzir_sequencia`), e a seção é do condutor desde a entrega até as linhas `imagem` saírem ou a vaga
                ser liberada, inclusive com o cliente fora. Falha fatal do condutor encerra a
                troca pelo caminho de falha e põe o motor em `erro`. A vaga é a primeira livre; com todas ocupadas, a fila do
                núcleo segura o pedido (ela admite no máximo `capacidade` gerações). A vaga e a base saem da admissão do condutor: o `start` leva a base prevista (`prever_base` no condutor vivo,
                0 sem condutor) e o `end` leva a efetiva em `real_engine.reused_tokens`. E16 (modelo com Engram,
                só com linha `bloco` no plano): falha ao abrir o mapa ou as vistas desliga o pré-aquecimento e não toca a
                requisição (`_obter_preaquecimento`); sem condutor vivo o pré-aquecimento começa antes de `_garantir_lote` (base 0), senão na
                admissão (`_PreaquecimentoVaga`); é encerrado no primeiro token e no `finally`, e o recibo vai em
                `real_engine.engram_prewarm` do `end` (None sem pré-aquecimento). A conclusão crua não passa por
                `parse_events` e sai com o `TokenizadorCru`; com `cache_prompt` falso, a base prevista e a efetiva são 0.
        """
        try:
            prompt = self._prompt_do_pedido(request)
            fmt = self._formato_modelo()
            tokenizador = self._obter_tokenizador()
            orcamento = _orcamento_da_sequencia(prompt, tokenizador, fmt)
        except InvalidRequest as recusa:
            yield recusa.event()
            return
        except Exception as erro:
            yield {"type": "error", "message": texto_falha(erro)}
            return
        id_requisicao = str(request.get("id") or "req_real")
        preaquecimento = None
        with self._trava_lote:
            self._ativas_lote += 1
            self._cancelar_temporizador()
        if self._preaquece_engram and any(tamanho > 1 for tamanho in prompt.plano):
            aquecedor = self._obter_preaquecimento()
            if aquecedor is not None:
                preaquecimento = _PreaquecimentoVaga(aquecedor, prompt.ids, prompt.plano)
        inicio = time.perf_counter()
        condutor = sequencia = falha = None
        base_prevista = 0
        with self._trava_lote:
            vivo = self._condutor
        if prompt.usar_prefixo and vivo is not None and vivo.falha is None:
            base_prevista = vivo.prever_base(prompt.chave if prompt.chave is not None else prompt.ids)
        try:
            if preaquecimento is not None and (vivo is None or vivo.falha is not None):
                # E16: a requisição vai esperar a abertura de uma troca; os pedaços 0 e 1 aquecem durante o preparo.
                preaquecimento.antecipar()
            yield {"type": "start", "id": id_requisicao, "prompt_tokens": len(prompt.ids),
                   "reused_tokens": base_prevista}
            yield {"type": "phase", "phase": "reading", "progress": 0.0}
            for _ in self._garantir_lote():
                yield {"type": "phase", "phase": "reading", "progress": 0.0}
            preparo_ms = (time.perf_counter() - inicio) * 1000
            with self._trava_lote:
                condutor, sessao = self._condutor, self._sessao_lote
            if condutor is None or sessao is None:
                raise ErroResidente("batch session released before admission")
            if orcamento is not None and fmt in ('mistral', 'glimmer'):
                recursos = condutor.recursos_prontidao
                if fmt == 'mistral' and 'ancora_substituivel=1' not in recursos:
                    raise ErroSequenciaLote('thinking_budget requires a Mistral engine with safe anchor replacement; '
                                            'update or rebuild the engine')
                orcamento.fronteira_mensagem = fmt == 'glimmer' and 'fronteira_mensagem=1' in recursos
            desde_stderr = sessao.tamanho_stderr()
            publicar = (lambda base: self._publicar_imagens(prompt, base)) if prompt.imagens else None
            admissao = condutor.admitir_com_sinais(
                id_requisicao, prompt.ids, prompt.maximo,
                preaquecimento.admitir if preaquecimento is not None else None,
                chave=prompt.chave, publicar=publicar, temperatura=prompt.temperatura, top_p=prompt.top_p,
                top_k=prompt.top_k, seed=prompt.seed, ignorar_eos=prompt.ignorar_eos,
                # `logprobs: 0` pede só o token gerado, que o motor devolve junto do mais provável.
                logprobs=0 if prompt.logprobs is None else max(1, prompt.logprobs),
                usar_prefixo=prompt.usar_prefixo, orcamento=orcamento)
            while sequencia is None:
                try:
                    next(admissao)
                except StopIteration as fim:
                    sequencia = fim.value
                else:
                    yield {"type": "phase", "phase": "reading", "progress": 0.0}
            eventos = conduzir_sequencia(condutor, sequencia, TokenizadorCru(tokenizador) if prompt.cru else tokenizador,
                                         prompt.paradas, anti_loop=prompt.anti_loop, logprobs=prompt.logprobs)
            if not prompt.cru:
                if fmt == "glimmer":
                    from dataclasses import replace as _replace_preparo
                    from ...tokenizer_glimmer15 import traduzir_eventos_glimmer15
                    eventos = parse_events(
                        traduzir_eventos_glimmer15(
                            eventos, prompt.preparo, fronteiras=sequencia.fronteiras_glimmer,
                            validar_abertura_privada=orcamento.validar_abertura_privada if orcamento is not None else None),
                        _replace_preparo(prompt.preparo, prefix=""),
                        False,
                        format_="qwen",
                    )
                else:
                    eventos = parse_events(eventos, prompt.preparo, prompt.raciocinio, format_=fmt)
            for evento in eventos:
                if preaquecimento is not None and evento.get("type") == "phase" and evento.get("phase") == "generating":
                    preaquecimento.encerrar()
                if (evento.get('type') == 'end' or evento.get('reason') == 'invalid_tool_call') and (
                        not prompt.cru and prompt.thinking_budget is not None and orcamento is None):
                    evento.setdefault('metrics', {})['reasoning_tokens'] = 0
                if evento.get("type") == "end":
                    self._metricas_stderr_lote(evento, sessao.ler_stderr(desde_stderr), sequencia.vaga)
                    evento["real_engine"] = {"mode": MODO_LOTE, "switch": self._detalhe["switch"],
                                            "setup_ms": preparo_ms, "reused_tokens": sequencia.base}
                    if self._preaquece_engram:
                        evento["real_engine"]["engram_prewarm"] = (
                            preaquecimento.encerrar() if preaquecimento is not None else None)
                yield evento
        except GeneratorExit:
            raise
        except InvalidRequest as recusa:
            falha = recusa
        except (RecusaSequencia, RecusaLinha) as recusa:
            motivo = recusa.motivo
            if sequencia.logprobs and motivo.startswith("entrar requires"):
                motivo = "the installed engine has no logprobs; run napkin pull or napkin build (%s)" % motivo
            falha = RecusaMotor(motivo, vaga=sequencia.vaga)
        except (ErroSequenciaLote, ErroPublicacaoImagens) as erro:
            falha = erro
        except (ErroLote, ErroResidente, ErroProtocoloLote, OSError) as erro:
            falha = erro
            if not isinstance(erro, BancadaOcupada):
                self._falha_lote(condutor, erro)
        except Exception as erro:
            falha = erro
            self._falha_lote(condutor, erro)
        finally:
            if sequencia is not None and not sequencia.concluida:
                condutor.encerrar(sequencia)
            if preaquecimento is not None:
                preaquecimento.encerrar()
            with self._trava_lote:
                self._ativas_lote -= 1
                if not self._ativas_lote:
                    self._agendar_liberacao()
        if isinstance(falha, InvalidRequest):
            yield falha.event()
        elif falha is not None:
            yield {"type": "error", "message": texto_falha(falha)}

    @staticmethod
    def _metricas_stderr_lote(evento: dict, texto_stderr: str, vaga: int) -> None:
        """Completa as métricas do `end` de uma vaga com as linhas do stderr marcadas com ` seq=<vaga>`.

        @param evento evento `end` vindo do condutor (alterado no lugar).
        @param texto_stderr stderr da troca desde a admissão da sequência.
        @param vaga vaga da sequência.
        @return None
        @llmdoc Com linhas `mtp verificado ... seq=<vaga>`, a aceitação passa a vir do stderr e
                `batch.fonte_mtp_aceitacao` vira `stderr`; sem elas, fica a do protocolo. As faltas do Engram
                vêm das linhas `engram_leitura_linhas ... seq=<vaga>`. A leitura começa na admissão: linhas de outra
                vaga ficam fora pelo sufixo, e a ocupante anterior da mesma vaga já recebeu `fim` antes da admissão.
        """
        metricas_stderr = extrair_metricas_stderr(texto_stderr, vaga)
        metricas, lote = evento["metrics"], evento.get("batch") or {}
        verificacoes = metricas_stderr["mtp_verificacoes"]
        propostos_stderr = metricas_stderr["mtp_drafts_propostos"]
        if verificacoes and propostos_stderr:
            metricas["mtp_acceptance"] = metricas_stderr["mtp_drafts_aceitos"] / propostos_stderr
            lote["fonte_mtp_aceitacao"] = "stderr"
        lote["mtp_verificacoes"] = verificacoes
        metricas["engram_misses"] = metricas_stderr["engram_faltas"]
        evento["batch"] = lote

    def _garantir_lote(self) -> Iterator[None]:
        """Garante a troca em lote aberta e pronta, rendendo sinais enquanto ela abre.

        @return Iterator[None] um sinal a cada INTERVALO_SINAL_PREPARO_S de espera.
        @throws BancadaOcupada a fila da GPU pediu a bancada; ErroResidente a abertura falhou (o motivo vem na
                mensagem).
        @llmdoc A abertura roda numa thread própria (`_abrir_lote`) e as requisições que chegam durante ela esperam
                a mesma abertura; um condutor em falha é descartado antes de abrir outra troca.
        """
        with self._trava_lote:
            if self._condutor is not None and self._condutor.falha is None:
                return
            if self._condutor is not None:
                self._descartar_lote(self._condutor)
            if self._abertura_lote is None:
                nova = {"pronta": threading.Event(), "erro": None}
                threading.Thread(target=self._abrir_lote, args=(nova,), name="mk395-abertura-lote", daemon=True).start()
                # Só com a thread no ar, que é quem a limpa, e com a trava, sem a qual ela não a limpa antes daqui.
                self._abertura_lote = nova
            abertura = self._abertura_lote
        while not abertura["pronta"].wait(INTERVALO_SINAL_PREPARO_S):
            yield None
        if abertura["erro"] is not None:
            erro = abertura["erro"]
            if isinstance(erro, BancadaOcupada):
                raise BancadaOcupada(str(erro))
            raise ErroResidente("the engine did not start: %s" % texto_falha(erro))

    def _aplicar_cota_refeita(self) -> None:
        """Troca a cota de memória da próxima sessão pela que o coordenador calcula com a memória livre de agora.

        @return None
        @throws ValueError configuração refeita inválida; OSError ilegível.
        @llmdoc Sem coordenador, ou quando ele não refaz a cota, a sessão abre com a que está em vigor.
        """
        caminho = self.refazer_cota() if self.refazer_cota is not None else None
        if caminho is None:
            return
        campos = json.loads(Path(caminho).read_text(encoding="utf-8"))
        self.orcamento_gpu_mb = campos.get("orcamento_gpu_mb")
        self.orcamento_ram_gb = campos.get("orcamento_ram_gb")
        self.multi_residente = campos.get("multi_residente")
        self._iniciar_perfil_lote(conferir_perfis_vagas(campos["perfis_vagas"]))
        self._atualizar(detalhe={"gpu_budget_mb": self.orcamento_gpu_mb, "ram_budget_gb": self.orcamento_ram_gb,
                                 "multi_resident": bool(self.multi_residente)})

    def _abrir_lote(self, abertura: dict) -> None:
        """Abre a troca em lote com a DLL do perfil, espera a prontidão, confere `lote=<N>` e sobe o condutor.

        @param abertura {"pronta": Event, "erro": exceção ou None}, sinalizado no fim.
        @return None
        @llmdoc Prontidão que não termina em `lote=<N> prefixo=vaga`, ou sem `radix_lugares` nos Qwen: nenhuma linha sai; a troca é encerrada pelo EOF
                da entrada (sem comando consumido) e o recibo final é conferido. O condutor sobe com o pedaço do M8B
                como capacidade da linha do plano. Falha de abertura fecha pipes e canal e põe o motor em `erro` (salvo
                a bancada cedida à fila da GPU); a próxima requisição tenta de novo.
        """
        sessao = None
        try:
            self._aplicar_cota_refeita()
            sessao = self._nova_sessao()
            sessao.esperar_pronto(PRONTIDAO_S)
            try:
                conferir_prontidao_lote(sessao.linha_pronto(), self.capacidade)
                # Mistral 5 e Muse Glimmer 1.5 não usam árvore Radix Engram: cada vaga reaproveita o próprio prefixo.
                lugares_radix = 0 if self._motor_nativo in ("mistral5", "glimmer15") else ler_lugares_radix(sessao.linha_pronto())
                kv_pool_vivo = ler_kv_pool_paginas(sessao.linha_pronto())
                mtp_max_pronto = ler_mtp_max_prontidao(sessao.linha_pronto())
                opcoes = opcoes_argv(self.argv_lote)
                paginas_pedidas = opcoes.get("lote_kv_paginas")
                if paginas_pedidas is not None and kv_pool_vivo != int(paginas_pedidas):
                    raise ErroProtocoloLote("readiness line kv_pool_paginas=%r does not match requested "
                                            "lote_kv_paginas=%s" % (kv_pool_vivo, paginas_pedidas))
                if opcoes.get("kv_cache") == "fp8" and self._motor_nativo != "mistral5" and kv_pool_vivo is None:
                    raise ErroProtocoloLote("kv_cache=fp8 requires kv_pool_paginas in the readiness line")
            except ErroProtocoloLote:
                final = sessao.encerrar(PRAZO_FIM_TROCA_S)
                self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
                sessao = None
                raise
            if mtp_max_pronto is not None:
                limite_mtp = mtp_max_pronto
            elif self._motor_nativo == "glimmer15":
                limite_mtp = 16
            elif self._motor_nativo == "mistral5":
                limite_mtp = 4
            else:
                limite_mtp = 8 if opcoes.get("dflash2_pesos") else 4
            recursos_prontidao = frozenset(sessao.linha_pronto().split())
            condutor = CondutorLote(sessao.comando_bruto, self.capacidade, self._obter_tokenizador().eos,
                                    nome="mk395-condutor-lote-%s" % sessao.troca,
                                    capacidade_linha=self.pedaco_lote,
                                    fatia_prefill_com_decode=(PEDACO_PREFILL_MISTRAL5 if self._motor_nativo == "mistral5"
                                                              else SUBBLOCO_PREFIXO),
                                    lugares_radix=lugares_radix,
                                    guarda_no_bloco=self._motor_nativo in ("mistral5", "glimmer15"),
                                    prefixo_sem_deslocamento=self._motor_nativo == "mistral5",
                                    limite_mtp_lote=limite_mtp,
                                    recursos_prontidao=recursos_prontidao,
                                    fim_em_leitura=('fim_parcial=1' in recursos_prontidao))
            with self._trava_lote:
                self._sessao_lote, self._condutor = sessao, condutor
                self._trava_retida = False
            self._atualizar("idle", {"session": "ready", "last_error": None, "kv_pool_paginas": kv_pool_vivo})
            self._disparar_preaquecimento_tabela_fundo()
        except BaseException as erro:
            abertura["erro"] = erro
            if sessao is not None:
                sessao.fechar()
                detalhe = {"session": "absent"}
                if sessao.final is not None and type(sessao.final.get("contaminado")) is bool:
                    detalhe["contaminated"] = sessao.final["contaminado"]
                self._atualizar(detalhe=detalhe)
            if not isinstance(erro, BancadaOcupada):
                self._marcar_erro("the engine did not start: %s" % texto_falha(erro))
        finally:
            with self._trava_lote:
                self._abertura_lote = None
            abertura["pronta"].set()

    def _falha_lote(self, condutor, erro: BaseException) -> None:
        """Trata a falha fatal vista por uma requisição: descarta o condutor e a troca e marca o erro.

        @param condutor condutor em que a falha ocorreu (None se a falha veio antes da admissão).
        @param erro exceção vista pela requisição.
        @return None
        @llmdoc Só a primeira requisição que vê a falha de um condutor o descarta (conferência por identidade).
        """
        with self._trava_lote:
            if condutor is not None and condutor is self._condutor and condutor.falha is not None:
                self._descartar_lote(condutor)
        self._marcar_erro("batch: %s" % texto_falha(erro))

    def _descartar_lote(self, condutor) -> None:
        """Abandona a troca de um condutor (chamado com a trava do lote).

        @param condutor condutor atual, já em falha ou só com vagas de pedidos cancelados (`shut_down`).
        @return None
        @llmdoc No segundo caso o fechamento espera a resposta da linha em curso, e a linha seguinte encontra o canal
                fechado e para o condutor. Fecha pipes e canal sem esperar o motor; o residente retém a troca e registra a
                contaminação, que aparece no detalhe quando o recibo final chega. No lote, `recusado <motivo>` não
                derruba a troca (o condutor usa `comando_bruto`). Os prefixos por vaga morrem com a troca (`erro`).
        """
        sessao, self._sessao_lote, self._condutor = self._sessao_lote, None, None
        self._acumular_prefixo_lote(condutor, "error")
        if sessao is None:
            return
        sessao.fechar()
        detalhe = {"session": "absent"}
        if sessao.final is not None and type(sessao.final.get("contaminado")) is bool:
            detalhe["contaminated"] = sessao.final["contaminado"]
        self._atualizar(detalhe=detalhe)

    def _liberar_lote(self) -> dict | None:
        """Para o condutor e encerra a troca em lote sem vaga ocupada (chamado com a trava do lote).

        @return dict resposta final da troca, ou None sem troca aberta.
        @throws ErroResidente requisição ou vaga ainda em curso, ou troca terminou fora do contrato.
        @llmdoc EOF da entrada só depois de todas as vagas com `fim <s>` confirmado: o motor em lote sai limpo. Os
                prefixos por vaga morrem com a troca (`fim_troca`) e os contadores do condutor somam-se aos anteriores.
        """
        if self._ativas_lote or (self._condutor is not None and self._condutor.ocupadas()):
            raise ErroResidente("batch with a request in progress: the session cannot be closed now")
        condutor, sessao = self._condutor, self._sessao_lote
        self._condutor = self._sessao_lote = None
        self._acumular_prefixo_lote(condutor, "exchange_end")
        limpar_cache_imagens()
        if sessao is None:
            return None
        try:
            if condutor is not None and condutor.falha is None:
                condutor.parar(PRAZO_FIM_TROCA_S)
            final = sessao.encerrar(PRAZO_FIM_TROCA_S)
        except Exception as erro:
            self._marcar_erro("batch exchange release: %s: %s" % (type(erro).__name__, erro))
            self._atualizar(detalhe={"session": "absent"})
            raise ErroResidente("batch exchange release: %s: %s" % (type(erro).__name__, erro)) from erro
        self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
        return final
