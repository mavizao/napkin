"""Adaptador do motor real do mk395: o servidor HTTP conversa com o residente dos pesos já vivo.

Responsabilidades:
- Anexar-se, pelo caminho cooperativo, a um `residente_pesos.exe` já carregado com `manter_vivo=1`: lê o registro
  `compartilhado.json` da carga, autentica o servidor do pipe de controle por PID e instante de criação, confere com
  `estado` que ele está persistente e limpo e nunca envia `encerrar`, nunca cria nem força o processo.
- Pedir uma troca (`motor`) com a DLL `mk395_motor.dll` e o argv do `mk395_host modo=serve`, conectar os dois pipes
  da troca e falar o protocolo de linha do serve (`bloco`, `passo`, `mtp`, `fim`) com os tokens em fluxo.
- Tokenizar com o tokenizador real do checkpoint e o chat template dele (reuso de `napkin.server.serve_395`), destokenizar
  em fluxo sem partir UTF-8 e aplicar as sequências de parada do pedido.
- Passar as ferramentas do pedido ao template (`tools`), re-renderizar o histórico com `tool_calls` e mensagens
  `tool`, acrescentar ao prompt o prefixo da chamada forçada e interpretar as chamadas do texto gerado pelo
  envoltório comum (`llm_http_server.tools.parse_events`).
- Ler as métricas que o motor escreve no stderr da troca (aceitação do MTP, faltas e espera do Engram) e medir no
  relógio do servidor TTFT, prefill, decode e duração.
- Com `preaquecer_engram` (E16), pedir ao sistema as páginas Engram dos próximos pedaços do prompt
  (`preaquecimento_engram.py`), só do sufixo efetivo e sem alterar argv, protocolo nem reaproveitamento do KV: na
  sessão aberta M8B de uma vaga e, no lote, por vaga (desde antes da abertura da troca quando a requisição a abre).
- Proteger a carga compartilhada pelo protocolo sempre concluído (prompt inteiro e `fim`), inclusive quando o cliente
  HTTP desiste no meio, porque um motor que sai fora do contrato contamina o residente. O argv não é comparado com o
  registro da carga. Os pesos que o motor usa são os bancos que o residente carregou da pasta dele (adotados pela
  DLL); o `pesos=` do argv da troca só monta o plano do motor e é a fonte única da pasta que o servidor lê
  (tokenizador, modelo ativo, pré-aquecimento do Engram), com o `contrato_carga.pesos` do registro só quando o argv
  não traz `pesos=`. Esse `pesos=` tem de ser a pasta carregada pelo residente: nada compara as duas, e um plano que
  pede banco maior que o do residente falha como estouro na DLL (adotar_bancos_residentes).
- Recusar como pedido inválido (`InvalidRequest`, 400 nos tradutores), antes do `start` e de abrir a troca, o
  pedido cujo prompt mais `min(max_tokens, MAX_OUTPUT)` passe do contexto carregado (com clamp monotônico de
  `max_tokens` em `MAX_OUTPUT` por `output_budget` do contrato); a mesma preparação
  (`_preparar_prompt`) serve à conferência prévia (`check_request`), que os tradutores chamam antes de abrir a
  resposta, inclusive em fluxo. O prompt preparado na conferência fica guardado pela forma exata do pedido e a geração
  do mesmo pedido o reaproveita (`_prompt_do_pedido`): um render do template e uma tokenização por pedido.
- Separar o raciocínio do modelo da resposta quando o prompt abre `<think>` (`llm_http_server.reasoning`, aplicado
  pelo mesmo envoltório antes das chamadas).
- Recusar no start o perfil com contexto por vaga acima de 262.144 que não tenha uma vaga só ou que passe do
  `max_position_embeddings` dos pesos (`conferir_contexto_do_perfil`, a mesma regra que o catálogo de perfis aplica).
- Tratar a resposta `recusado <motivo>` do motor (`RecusaMotor`, 400 com `engine_refusal`): parar de enviar linhas,
  encerrar a troca pelo EOF e conferir o recibo final limpo, sem pôr o motor em `erro`.

Dono da bancada (decisão do usuário de 19/11/2026): o servidor sobe sempre com o motor simulado; o `MotorReal` só é
criado por ordem explícita (`--engine-config`), nunca como padrão nem por fallback. Ao ligar, toma sem esperar a trava
exclusiva da GPU no Windows (a mesma da admissão da bancada nativa); ocupada, recusa com erro
explícito. A trava fica com o motor enquanto houver troca aberta e é devolvida, com a troca e o canal, depois de
`liberar_apos_ocioso_s` sem requisição ou em `shut_down()`. Depois da ociosidade, a requisição seguinte a toma de novo,
também sem esperar; depois do `shut_down()`, também, mas só sem `intervalo_cessao_s`. Com ele ligado e uma SondaFilaGPU
(a padrão ou injetada), o `shut_down()` fecha a sonda de vez e toda troca nova, inclusive a do `start_engine`, é
recusada como bancada ocupada, com o motivo "sonda da fila fechada": o motor desligado não volta a abrir troca.
A pedido (`POST /api/motor/iniciar`, que as ferramentas de troca chamam depois das conferências pós-partida),
`start_engine` abre a troca do perfil carregado pelo mesmo caminho do primeiro pedido, para o primeiro pedido não
pagar o preparo; a troca aberta assim segue a mesma política de ociosidade e de cessão.
Com `intervalo_cessao_s` (E17), a fila da GPU tem precedência sobre a sessão ociosa: um vigia consulta a cada intervalo
a sonda de cessão (no Windows, evento global retido pela bancada que pede a GPU) e, com a sessão entre
requisições, a fecha pelo EOF e solta a trava na hora; enquanto o sinal durar, troca
nova é recusada como bancada ocupada. Assim a sessão aberta pode ficar viva entre os turnos do chat (ociosidade longa)
sem prender as provas da fila nem o fechamento autenticado do HTTP (que exige sessão ausente e trava solta).

Três modos, escolhidos pelo argv:
- `sessao_continua` (argv sem `prefill_grande=2048`): uma troca atende muitas requisições; cada `fim` zera o
  estado. Prefill em blocos MKG1 64/32/16 (se o argv declarar `prefill16/32/64`) ou M1, decode MTP3. A sessão
  segura o canal de controle (o residente só aceita um cliente) e é liberada depois de `liberar_apos_ocioso_s`.
- `troca_por_requisicao` (argv com `prefill_grande=2048`): a rota rápida exige `prefill_prompt_tokens=<N>` antes
  de subir o motor, então cada requisição paga uma troca inteira (dezenas de segundos de preparo do motor). Com
  `prefill_M8B=sim` no argv (executor de prefill M8B), o prefixo do prefill grande de até
  `PREFIXO_MAXIMO_BLOCO_UNICO` (19600) tokens vai numa linha `bloco` única; acima disso a troca recebe também
  `prefill_pedaco_M8B=8192` (`PEDACO_M8B`) e o prefixo vai em linhas `bloco` sucessivas de até 8192 tokens, cada
  uma na posição seguinte do mesmo KV.
- `sessao_aberta` (argv com `prefill_grande=2048` e `prefill_sessao=aberta`, DLL da FRENTE-SESSAO): uma troca da
  rota 2048 atende muitas requisições, sem subir troca nova por pedido. Cada requisição começa pelo cabeçalho
  `requisicao <total>` (resposta `requisicao <ordinal>`), segue o mesmo plano de prefill da troca por requisição e
  termina no `end`; a troca só fecha pelo EOF entre requisições (ociosidade ou `shut_down()`). A recusa do cabeçalho
  ou da primeira linha de uma requisição (`recusado <motivo>`) recusa só aquele pedido (400 `engine_refusal`) e a
  sessão continua. Com `prefill_M8B=sim` exige `prefill_pedaco_M8B=<P>`: o prefixo vai em linhas de até P tokens,
  sem o limite da linha única. Com `prefill_prefixo_reaproveitado=sessao` no argv (DLL da JUNCAO-KV-SESSAO), o KV do
  prefixo é reaproveitado entre as requisições da sessão: o HOST guarda o prefixo no último múltiplo de 2048 de cada
  prompt, o CachePrefixoSessao (prefixo_kv.py) decide a base da requisição seguinte e o cabeçalho vira
  `requisicao <total> reaproveitar=<base> fnv=<hex>`; o prompt segue a partir da base, com o plano cortado na guarda
  (`plano_prefill_reaproveitado`), e a base volta ao cliente em `reused_tokens`.

Vagas no start (`vagas` da configuração, 1, 2 ou 4; `--slots` do `__main__` sobrepõe): 1 (padrão) é um dos três modos
acima, exatamente como sem a chave, salvo quando a configuração traz `perfis_vagas["1"]` (`usa_perfil_lote`). Com 2 ou
4, e com 1 e o perfil "1" (o perfil de uma vaga do modo `-fast`, `gdn_mxfp4`, que o HOST só serve pelo `serve_lote`),
o modo é `lote` (LOTE-MUX v1 de `protocolo_lote.py`, condutor
multiplexado de `condutor_lote.py`): o perfil `perfis_vagas["<N>"]` da configuração dá a DLL de lote e o manifesto
próprio do perfil, lidos pelo caminho, sem conferência de SHA-256; o argv da troca é
`argv_troca_lote(argv_de_manifesto(manifesto), N, lote_programas, lote_rota, lote_pedaco_M8B,
lote_prefixo_reaproveitado)`, com o `contexto=`
do T por vaga (262144, 131072 ou 65536), que vira `contexto_max`; o perfil "1" pode vir sem `lote_programas` (não há
programa justaposto de uma vaga). Uma troca atende até N requisições ao mesmo tempo, cada uma
numa vaga, e o núcleo lê `capacidade` (N) para admitir N gerações; com todas as vagas ocupadas, a requisição espera na
fila do núcleo. O lote não tem sessão aberta. Sem a chave `lote_prefixo_reaproveitado` no perfil, cada requisição
recalcula o prompt inteiro na vaga e `cache_prefixo` sai indisponível com MOTIVO_SEM_CACHE_PREFIXO_LOTE. Com
`lote_prefixo_reaproveitado: "vaga"` no perfil (frente VAGAS-ADAPTATIVO), o argv da troca ganha
`lote_prefixo_reaproveitado=vaga`, a prontidão tem de terminar em `lote=<N> prefixo=vaga` e o KV do prefixo é
reaproveitado por vaga: o HOST guarda em cada vaga o prefixo no último múltiplo de 2048 do prompt que passou por
ela, o condutor (`CondutorLote` com `prefixo_por_vaga`) escolhe a vaga livre cujo prefixo guardado é prefixo exato do
prompt novo e abre a sequência com `entrar ... reaproveitar=<G> fnv=<hex>`, o prompt segue a partir de G pelo plano
cortado na guarda (`plano_prefill_reaproveitado` com o pedaço do perfil), a base prevista vai no `start`, a efetiva
em `real_engine.reused_tokens` do `end`, e `prefix_cache` sai disponível com as posições por vaga. A recusa
da vaga pelo motor (`recusado_seq`) vira `RecusaMotor` (400 `engine_refusal`) só daquela requisição, e a troca segue.
A cessão à fila da GPU espera todas as vagas livres. Ferramentas (E21) no lote: cada requisição prepara as próprias
ferramentas no `_preparar_prompt` (template com `tools` e prefixo forçado nos IDs que vão à vaga) e a geração da vaga
passa pelo próprio `parse_events`, com interpretador e diagnóstico criados por requisição; nada de tool use
fica no motor, no condutor ou no protocolo, e o HOST só vê IDs, como sem ferramentas.

Subir o residente em modo serve (documentado, não executado por este módulo): o residente nasce uma única vez pelo
dono da bancada rodando `napkin-resident controle=<nome> pesos=<dir> contexto=<contexto da carga, 262144 por padrão>
manter_vivo=1` (100% sem HSACO externo) e grava o registro com o nome do controle e a identidade do processo. Este
adaptador só precisa do caminho desse registro, da biblioteca compartilhada do motor compilada no mesmo commit do
residente e de um argv de serve (`[biblioteca, chave=valor, ...]`).

@package napkin.server.motor
@llmdoc MotorReal: adaptador do residente (canal de controle por pipe nomeado, troca da DLL, protocolo de linha do
        serve, tokenizador real e métricas do stderr), com uma vaga (três modos) ou em lote de 1, 2 ou 4 vagas
        (perfil `perfis_vagas`, condutor multiplexado). Transporte e tokenizador são injetáveis para os testes com um
        residente falso; em produção usa TransporteWin32 e TokenizadorCheckpoint no Python do Windows.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from llm_http_server.contract import (REFUSAL_CONTEXT_EXCEEDED, REFUSAL_ENGINE, REFUSAL_MEDIA_EXCEEDED,
                                      REFUSAL_VISION_MISSING, ROLES, Capabilities, Engine, InvalidRequest, Media,
                                      MediaBudget, output_budget)
from llm_http_server.reasoning import MISTRAL_THINKING_END, THINKING_END
from llm_http_server.tools import PreparedTools, parse_events, prepare_tools, validate_history

from .base import MODELO_PADRAO, id_no_modo_gdn, interpretar_modo_gdn_mxfp4
from .bancada_windows import NOME_GPU, PossePOSIX, PosseWindows, SondaPOSIX, SondaWindows
from .cessao import ErroSonda, ErroSondaAposRetentativas, ErroSondaFechada, SondaFilaGPU
from .condutor_lote import (POLITICA_LOTE_NPU_PADRAO, CondutorLote, ErroLote, ErroSequenciaLote, conduzir_sequencia,
                            estado_de_lote, validar_politica_lote_npu)
from .montador import MontadorTexto
from .preaquecimento_engram import PreaquecimentoEngram, PreaquecimentoRequisicao
from .prefixo_kv import CachePrefixoSessao, plano_prefill_reaproveitado
from .protocolo_lote import (FONTE_IMAGEM_PREFIXO, LOGPROBS_MAXIMO, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA, ROTAS_LOTE,
                             TEMPERATURA_MINIMA_ESTOCASTICA, ErroProtocoloLote, ImagemLinha, RecusaLinha,
                             RecusaSequencia, argv_troca_lote, conferir_prontidao_lote, ler_kv_pool_paginas,
                             ler_programas_justapostos, ler_suporte_subbloco_prefill, linhas_imagem_max, pedaco_M8B)
from .visao import (IdsVisao, ImagemPreparada, PromptTokenizado, carregar_tokenizador_texto_comum, chave_identidade,
                    ids_visao_do_tokenizador, imagem_de_bytes, limpar_cache_imagens, montar_ids_prompt)

MARCA_PRONTO = b"serve MTP pronto k=3 "
BLOCO_FIM_STDERR = 65536
BLOCO_EXTERNO = 2048
CAUDA_EXTERNA_MINIMA = 16
BLOCOS_MKG1 = (64, 32, 16)
DRAFTS_MTP = 3
LIMITE_MTP = 4
CHAVES_MTP = ("programa_mtp", "manifesto_mtp", "programa_draft", "manifesto_draft", "programa_publicar",
              "manifesto_publicar")
# @llmdoc Chaves da configuração que montam a SondaFilaGPU padrão. Só valem com `intervalo_cessao_s` ligado e sem
#   `sonda_fila` injetada; fora disso o construtor recusa com ValueError, em vez de descartá-las.
CHAVES_SONDA_WSL = frozenset({"sonda_wsl_tentativas", "sonda_wsl_prazo_s", "sonda_wsl_espera_s", "sonda_wsl_modo"})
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
# @llmdoc Prazo padrão da prontidão nativa do motor (`aguardar_pronto`), contado depois dos pipes conectados. Cobre só
#   o preparo da troca: o prefill começa depois da prontidão (a prova de 257000 tokens do CONTEXTO-262K, R2b, mede o
#   prefill "desde a prontidão nativa"), e o preparo medido no HTTP (metricas.sqlite do SERVIDOR-HTTP-1170,
#   `preparo_ms`) ficou entre 16,3 s e 30,6 s, sem crescer com o prompt (18816 tokens: 17,9 s). 900 s é 29 vezes o
#   maior preparo medido; o prompt de 262144 tokens não muda esse prazo.
PRONTIDAO_PADRAO_S = 900.0
# @llmdoc Prazo padrão da resposta final do residente depois do EOF da entrada (`SessaoTroca.encerrar`). Só vale para o
#   encerramento depois da última resposta: todo `encerrar` chega depois do `fim` confirmado (prompt inteiro e saída já
#   respondidos, inclusive após interrupção, em que o resto do prompt é enviado antes) ou depois de uma recusa da
#   primeira linha. Nunca há prefill nem decode em curso nesse prazo, então ele não depende do contexto nem da saída.
PRAZO_FIM_TROCA_PADRAO_S = 120.0
MODOS = ("continuous_session", "session_per_request", "open_session", "batch")
# @llmdoc Números de vagas que o start aceita (`vagas` da configuração ou `--slots`): 1 é a E17-R2 ou, com o perfil
#   `perfis_vagas["1"]`, o lote de uma vaga do modo `-fast`; 2 e 4 são os perfis de lote (`perfis_vagas`). Outro valor
#   é erro no start, nunca fallback.
VAGAS_ACEITAS = (1, 2, 4)
# @llmdoc Chave de `perfis_vagas` do perfil de uma vaga servido pelo lote (`serve_lote=1`): o modo `-fast` (gdn_mxfp4)
#   só existe no `serve_lote` do HOST, então o perfil de 1 vaga dele vai pelo LOTE-MUX v1 com uma vaga, não pela sessão
#   aberta. Sem a chave, 1 vaga é a sessão de sempre.
PERFIL_LOTE_UMA_VAGA = "1"
# @llmdoc Prompts preparados guardados entre a conferência prévia e a geração (`MotorReal._prompt_do_pedido`). A
#   requisição em curso não ocupa posição: a entrada sai do guarda no começo de `generate` e de `_gerar_lote`. As posições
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
CHAVES_PERFIL_VAGAS = ("motor_dll", "manifesto_referencia", "lote_rota", "lote_pedaco_M8B")
CHAVES_OPCIONAIS_PERFIL_VAGAS = (OPCAO_PREFIXO_LOTE, "lote_programas", "dflash2_pesos", "dflash2_al_min",
                                 "lote_radix_slots", "lote_quente_linhas", "lote_kv_paginas", "kv_cache",
                                 "motor_nativo", "yarn_fator")
# @llmdoc Chaves de SHA-256 que as configurações do catálogo de produção ainda trazem em `perfis_vagas.<N>`
#   (`SHA256_motor_dll` e `SHA256_manifesto`): aceitas na forma e nunca lidas, porque nenhum SHA-256 decide o fluxo do
#   servidor (decisão do usuário de 08/12/2026). Saem desta tupla quando as configurações forem regravadas sem elas.
#   O `contexto` do perfil também é aceito e nunca lido: o T por vaga é o `contexto=` do manifesto do perfil, a mesma
#   fonte do motor da troca, para o servidor não anunciar um limite que o motor não honra.
CHAVES_IGNORADAS_PERFIL_VAGAS = ("SHA256_motor_dll", "SHA256_manifesto", "contexto")
OPCAO_PEDACO_M8B = "prefill_pedaco_M8B"
# @llmdoc Tamanho máximo de cada linha `bloco` do executor M8B na rota longa (prefixo acima de
#   PREFIXO_MAXIMO_BLOCO_UNICO), passado ao HOST como `prefill_pedaco_M8B=8192`. Provado na GPU (prova de bits, md5 e
#   resíduo iguais) com contexto=262144, quente_linhas=16000000 e prefill_estacionamento_bancos=1, em prompts de 30000
#   e 257000 tokens (CONTEXTO-262K-20261125). Na troca por requisição entra só acima do limite; na sessão aberta vem
#   no argv base e vale para todo prompt.
PEDACO_M8B = 8192
# @llmdoc Maior prefixo do prefill grande (blocos de 2048 e cauda de 16 ou mais, mesmo cálculo do HOST) que vai numa
#   linha `bloco` única com `prefill_M8B=sim`; acima dele o prefixo vai em pedaços de PEDACO_M8B. Motivo: na troca
#   45 do HTTP de produção (25/11/2026 17:59, DLL 79a67096), o prompt de 19.640 tokens foi numa linha única e a
#   telemetria `perfil_HOST_E3` do HOST, de capacidade fixa de 128 registros, recebeu 272 (`valido=0`); o motor saiu
#   com código 2 e o residente
#   ficou contaminado. A DLL r2 da telemetria (e2fe51d4, produção desde 26/11/2026 00:06) tem capacidade de 512
#   registros; com ela, a rodada TEL-LONGO-TEL2-85W-20261125-R1b (26/11/2026 02:11, 85 W) pôs 19.600 tokens numa
#   linha única (10 sub-blocos) com `estado=ok`, `perfil_HOST_E3 registros=274 capacidade=512 valido=1`, motor em
#   código 0 e residente limpo. O limite é esse prefixo medido, não um valor extrapolado: acima dele a linha única não
#   tem prova de memória (a rodada focal de 30000 do CONTEXTO-262K, linha única com S forçado, terminou com código 2),
#   e a rota em pedaços tem. Até ele a linha única fica como estava, sem mudança de bits.
PREFIXO_MAXIMO_BLOCO_UNICO = 19600
# @llmdoc Motivo publicado em `state()["prefix_cache"]` quando o reaproveitamento do KV do prefixo não está ligado:
#   ele exige a sessão aberta (`prefill_sessao=aberta`) com `prefill_prefixo_reaproveitado=sessao` no argv e a DLL da
#   JUNCAO-KV-SESSAO; fora disso cada requisição recalcula o histórico inteiro. Texto em inglês porque o painel o
#   mostra na dica do cartão do cache.
MOTIVO_SEM_CACHE_PREFIXO = ("The engine recomputes the history on every request: prefix KV reuse requires "
                            "prefill_sessao=aberta with prefill_prefixo_reaproveitado=sessao.")
# @llmdoc Motivo publicado em `state()["prefix_cache"]` no modo lote sem `lote_prefixo_reaproveitado` no perfil: o
#   HOST de lote só guarda o prefixo por vaga com `lote_prefixo_reaproveitado=vaga` no argv, então sem a chave cada
#   requisição recalcula o prompt inteiro na vaga. Em inglês, pelo mesmo motivo de MOTIVO_SEM_CACHE_PREFIXO.
MOTIVO_SEM_CACHE_PREFIXO_LOTE = ("The batch engine recomputes the history on every request: per-slot prefix KV "
                                 "reuse requires lote_prefixo_reaproveitado=\"vaga\" in the slot profile.")

_RE_FALTAS = re.compile(r"^engram_leitura_linhas .*?\bfaltas=(\d+)")
_RE_ESPERA = re.compile(r"^perfil_HOST_E3 fase=Engram_espera_linhas_auxiliar .*?\bparede_HOST_ns=(\d+)")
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
    """O motor respondeu `recusado <motivo>` a uma linha do protocolo.

    @llmdoc A DLL com a recusa limpa só a dá à primeira linha da troca, antes de qualquer mudança de estado, e
            depois disso responde `recusado` a toda linha até o EOF da entrada, saindo com código 0. Quem conduz
            não envia mais nada: encerra a troca (EOF) e confere o recibo final (`_concluir_apos_interrupcao`); só
            com o recibo limpo a falha sai como 400 (`engine_refusal`). A DLL sem a recusa nunca responde `recusado`.
            Na sessão aberta (`por_requisicao`) a recusa vale só para a requisição: o cabeçalho ou a primeira linha
            dela foi recusado, a sessão volta para entre requisições e a troca continua aberta. No lote (`vaga`), a
            recusa (`recusado_seq` ou `recusado`) vale só para a requisição daquela vaga e a troca segue.
    """

    def __init__(self, motivo: str, por_requisicao: bool = False, vaga: int | None = None) -> None:
        """Guarda o motivo dado pelo motor.

        @param motivo texto ASCII depois de `recusado ` (ou de `recusado_seq <s> `).
        @param por_requisicao verdadeiro na sessão aberta, em que a troca segue viva depois da recusa.
        @param vaga vaga do lote recusada, ou None fora do lote; com vaga a recusa é sempre por requisição.
        @return None
        @llmdoc A mensagem leva o motivo para o cliente e diz o escopo da recusa, em inglês como as demais recusas 400
                (`InvalidRequest`); o motivo é o texto do motor, sem tradução.
        """
        if vaga is not None:
            escopo, por_requisicao = "the request in batch slot %d (the exchange continues)" % vaga, True
        elif por_requisicao:
            escopo = "the request in the open session (the exchange continues)"
        else:
            escopo = "the first line of the exchange"
        super().__init__(REFUSAL_ENGINE, "engine refused %s without changing state: %s" % (escopo, motivo))
        self.motivo = motivo
        self.por_requisicao = por_requisicao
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
    """Lê o `max_position_embeddings` do `config.json` de uma pasta de pesos.

    @param pasta_pesos pasta do checkpoint (caminho Windows ou POSIX).
    @return int o limite de posições do modelo de texto: `text_config.max_position_embeddings` quando o `config.json`
            tem `text_config` (modelos multimodais, como os dois Qwen do catálogo), senão o do topo.
    @throws LimiteDosPesosIlegivel `config.json` ilegível (a falha de leitura vai encadeada), JSON inválido ou campo
            ausente, não inteiro ou menor que 1.
    @llmdoc Só é lido para perfis acima de CONTEXTO_MAXIMO_VARIAS_VAGAS (`conferir_contexto_do_perfil`), então os
            perfis de até 262.144 não ganham leitura nem falha nova. Sem valor legível o perfil é recusado: nada é
            presumido.
    """
    caminho = _caminho_leitura_local(pasta_pesos) / "config.json"
    try:
        configuracao = json.loads(caminho.read_text(encoding="utf-8"))
    except OSError as erro:
        raise LimiteDosPesosIlegivel("weights config.json unreadable: %s (%s)" % (caminho, erro)) from erro
    except json.JSONDecodeError as erro:
        raise LimiteDosPesosIlegivel("weights config.json unreadable as JSON: %s (%s)" % (caminho, erro)) from erro
    texto = configuracao.get("text_config") if isinstance(configuracao, dict) else None
    origem = texto if isinstance(texto, dict) else configuracao
    limite = origem.get("max_position_embeddings") if isinstance(origem, dict) else None
    if isinstance(limite, bool) or not isinstance(limite, int) or limite < 1:
        raise LimiteDosPesosIlegivel("weights config.json without a positive integer max_position_embeddings: %s (%r)"
                                     % (caminho, limite))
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
    """Texto público de uma falha do caminho do lote, sem o nome da classe Python.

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
            `contrato_carga` ({pesos, contexto}) e `motor_dll`.
    @throws OSError arquivo ilegível; ValueError JSON sem o nome do controle ou sem PID e criação do servidor dele.
    @llmdoc Só leitura de arquivo: não abre o canal nem toca no processo. O nome do controle e o par PID mais FILETIME
            são usados para abrir o canal certo; o `contrato_carga` só dá padrões (pasta dos pesos e contexto) e não
            é comparado com nada.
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
    @return list[str] argv sem `prefill_prompt_tokens=`, que o adaptador acrescenta por requisição.
    @throws OSError leitura recusada; ValueError manifesto sem argv.
    @llmdoc Um manifesto de prompt menor que 2048 já veio sem as chaves NPU: para a rota NPU use um manifesto de
            prompt com prefixo de ao menos um bloco 2048.
    """
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    argv = dados.get("argumentos_HOST")
    if not isinstance(argv, list) or len(argv) < 2:
        raise ValueError("manifest without argumentos_HOST: %s" % caminho)
    return [a for a in argv if not a.startswith("prefill_prompt_tokens=")]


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
    @throws ValueError argv sem executável/opções, argumento posicional sem `=`, modo diferente de serve, plano textual
            já presente, `prefill_sessao` diferente de `aberta`, `prefill_prefixo_reaproveitado` diferente de `sessao`
            ou sem a sessão aberta, ou opção malformada.
    @llmdoc Só a forma que o servidor usa para montar as linhas de cada requisição. Os pesos e o contexto não são
            comparados com o registro da carga; os pesos vêm dos bancos do residente e o `pesos=` do argv só monta
            o plano do motor.
    """
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("serve argv requires a list of non-empty strings with executable and options")
    opcoes = opcoes_argv(argv)
    if opcoes.get("modo") != "serve":
        raise ValueError("real engine argv requires modo=serve")
    if "prefill_prompt_tokens" in opcoes:
        raise ValueError("prefill_prompt_tokens is added per request; remove it from the base argv")
    if opcoes.get("prefill_sessao", "aberta") != "aberta":
        raise ValueError("prefill_sessao accepts only aberta")
    if opcoes.get("prefill_prefixo_reaproveitado", "sessao") != "sessao" or (
            "prefill_prefixo_reaproveitado" in opcoes and "prefill_sessao" not in opcoes):
        raise ValueError("prefill_prefixo_reaproveitado accepts only sessao, together with prefill_sessao=aberta")
    return opcoes


def prefixo_grande_texto(total: int) -> int:
    """Prefixo do prefill grande de um prompt textual, pelo mesmo cálculo do HOST.

    @param total tokens do prompt (>= 0).
    @return int blocos de 2048 mais a cauda quando ela tem 16 tokens ou mais (cauda menor fica fora).
    @throws ValueError total negativo.
    @llmdoc Cópia de `prefixo_grande_texto` do mk395_host.cpp (árvore PREFILL-M8B-B3): é por esse valor, calculado do
            `prefill_prompt_tokens`, que o HOST decide a linha única do M8B e dimensiona a arena. Abaixo de 16 tokens
            devolve 0.
    """
    if total < 0:
        raise ValueError("large prefill prefix requires a non-negative total")
    cauda = total % BLOCO_EXTERNO
    return total - cauda + (cauda if cauda >= CAUDA_EXTERNA_MINIMA else 0)


def usa_pedacos_M8B(total: int) -> bool:
    """Diz se o prompt vai pela rota longa do M8B, em pedaços de PEDACO_M8B.

    @param total tokens do prompt.
    @return bool verdadeiro quando o prefixo do prefill grande passa de PREFIXO_MAXIMO_BLOCO_UNICO.
    @llmdoc Só vale com `prefill_M8B=sim` e sem `prefill_pedaco_M8B` no argv base (troca por requisição). A mesma
            decisão escolhe o plano (`plano_prefill`) e acrescenta `prefill_pedaco_M8B` ao argv da troca
            (`MotorReal._sessao_para`), para que o HOST e as linhas enviadas concordem.
    """
    return prefixo_grande_texto(total) > PREFIXO_MAXIMO_BLOCO_UNICO


def tamanho_bloco_unico(restante: int) -> int:
    """Tamanho da linha `bloco` única do executor de prefill M8B para o prompt que falta.

    @param restante tokens do prompt ainda não enviados (>= 1).
    @return int tokens da linha `bloco`, ou 1 quando o que falta é a cauda M1.
    @throws ValueError restante menor que 1.
    @llmdoc Mesma regra do `tamanho_bloco_unico` do condutor CONDUTOR-prefill-M8B-r1: o prefixo do prefill grande
            são os blocos de 2048 mais a cauda quando ela tem 16 tokens ou mais; cauda menor que 16 fica fora e vai
            em `passo`. Com menos de 16 tokens no total, tudo vai em M1. Na rota longa, `plano_prefill` limita cada
            linha ao pedaço.
    """
    if restante < 1:
        raise ValueError("single block requires at least one remaining token")
    if restante < CAUDA_EXTERNA_MINIMA:
        return 1
    return prefixo_grande_texto(restante)


def plano_prefill(total: int, prefill_m: int, bloco_unico: bool = False, pedaco: int = 0) -> list[int]:
    """Tamanhos dos comandos de prefill de um prompt, na ordem.

    @param total tokens do prompt (>= 1).
    @param prefill_m maior bloco permitido: 2048 (rota externa), 64, 32, 16 ou 1.
    @param bloco_unico verdadeiro com `prefill_M8B=sim` no argv: o prefixo do prefill grande vai pelo executor M8B.
    @param pedaco `prefill_pedaco_M8B` do argv (múltiplo de 2048 de 4096 a 32768) ou 0: com bloco_unico, o prefixo
           que passa de 2048 vai em linhas sucessivas de min(pedaco, o que falta do prefixo), sem o limite da linha
           única (mesma regra do rodar_serve_texto da árvore PREFILL-M8B-PEDACOS). Com 0 e prefixo acima de
           PREFIXO_MAXIMO_BLOCO_UNICO (`usa_pedacos_M8B`), o pedaço é PEDACO_M8B.
    @return list[int] tamanho de cada comando (1 = `passo`, maior que 1 = `bloco`).
    @throws ValueError prefill_m fora dos valores do serve, total menor que 1, bloco único fora da rota 2048 ou
            pedaço fora da forma ou sem bloco único.
    @llmdoc Rota 2048: blocos de 2048 no prefixo e a cauda num bloco externo de 16 a 2047 ou em passos M1 se for
            menor que 16 (regra do condutor da triagem, aceita por rodar_serve_texto). Executor M8B (protocolo do
            PEDIDOS-HOST.md do EXECUTOR-M8B-20261125): sem pedaço e com prefixo até PREFIXO_MAXIMO_BLOCO_UNICO, uma
            linha `bloco 0` com os blocos de 2048 e a cauda de 16 ou mais (o HOST particiona em sub-blocos e trata o
            resto), e a cauda menor que 16 em passos M1; até 2048 tokens o plano sai igual ao da rota 2048. Com
            pedaço (o do argv, na sessão aberta, ou PEDACO_M8B na rota longa da troca por requisição), o prefixo
            acima de 2048 vai em linhas de até `pedaco` tokens, cada uma num múltiplo de 2048, e a cauda menor que 16
            em passos: é a mesma partição do `tamanho_pedaco` do condutor CONDUTOR-prefill-CONTEXTO-262K-r1. MKG1: o
            maior entre 64/32/16 que caiba, senão M1.
    """
    if prefill_m not in (1, BLOCO_EXTERNO) + BLOCOS_MKG1 or total < 1:
        raise ValueError("invalid prefill plan: total=%r prefill_m=%r" % (total, prefill_m))
    if bloco_unico and prefill_m != BLOCO_EXTERNO:
        raise ValueError("M8B single block requires the 2048 route: prefill_m=%r" % prefill_m)
    if pedaco and (not bloco_unico or pedaco < 2 * BLOCO_EXTERNO or pedaco > 32768 or pedaco % BLOCO_EXTERNO):
        raise ValueError("M8B chunk requires a single block and a multiple of 2048 from 4096 to 32768: %r" % pedaco)
    if bloco_unico and not pedaco and usa_pedacos_M8B(total):
        pedaco = PEDACO_M8B
    plano, restante = [], total
    prefixo = prefixo_grande_texto(total)
    while restante:
        consumidos = total - restante
        if pedaco and prefixo > BLOCO_EXTERNO and consumidos < prefixo:
            m = min(pedaco, prefixo - consumidos)
        elif pedaco and prefixo > BLOCO_EXTERNO:
            m = 1
        elif bloco_unico:
            m = tamanho_bloco_unico(restante) if restante == total else 1
        elif prefill_m == BLOCO_EXTERNO:
            m = min(restante, BLOCO_EXTERNO) if restante >= CAUDA_EXTERNA_MINIMA else 1
        else:
            m = next((b for b in BLOCOS_MKG1 if b <= restante and b <= prefill_m), 1)
        plano.append(m)
        restante -= m
    return plano


def extrair_metricas_stderr(texto: str, seq: int | None = None) -> dict:
    """Extrai do stderr de uma requisição as métricas que o motor publica.

    @param texto linhas completas do stderr da troca escritas durante a requisição.
    @param seq vaga da troca em lote: só contam as linhas que terminam em ` seq=<vaga>`; None = todas (uma vaga).
    @return dict `engram_faltas` (soma de `faltas=` das linhas `engram_leitura_linhas`), `engram_espera_ms` (soma
            de `parede_HOST_ns` da fase `Engram_espera_linhas_auxiliar` do `perfil_HOST_E3`, em ms),
            `mtp_drafts_aceitos` (soma dos drafts aceitos em `mtp verificado` e `mtp adaptativo_t8`),
            `mtp_drafts_propostos` (soma dos drafts propostos correspondentes) e `mtp_verificacoes`
            (quantidade total dessas linhas). Grandeza sem nenhuma linha fica None, nunca 0.
    @llmdoc As faltas e a espera do Engram só aparecem no prefill grande; o decode não publica o nível quente. No lote
            o motor põe ` seq=<s>` no FIM das linhas `mtp verificado`, `mtp adaptativo_t8`, `mtp tempos` e
            `engram_leitura_linhas` (RESPOSTA-D15.md item 2); o `perfil_HOST_E3` não traz a vaga, então a espera do
            Engram fica None por vaga.
    """
    faltas, espera_ns, aceitos, propostos, verificacoes = [], [], [], [], 0
    sufixo = None if seq is None else " seq=%d" % seq
    for linha in texto.splitlines():
        if sufixo is not None and not linha.rstrip().endswith(sufixo):
            continue
        if (m := _RE_FALTAS.match(linha)):
            faltas.append(int(m.group(1)))
        elif (m := _RE_ESPERA.match(linha)):
            espera_ns.append(int(m.group(1)))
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
        "engram_espera_ms": sum(espera_ns) / 1e6 if espera_ns else None,
        "mtp_drafts_aceitos": sum(aceitos) if aceitos else None,
        "mtp_drafts_propostos": sum(propostos) if propostos else None,
        "mtp_verificacoes": verificacoes,
    }


def conferir_perfis_vagas(perfis) -> dict:
    """Confere a forma do bloco `perfis_vagas` da configuração, sem ler arquivo nenhum.

    @param perfis valor de `perfis_vagas`: dict com as chaves "1", "2" e/ou "4", cada uma com todas as chaves de
           CHAVES_PERFIL_VAGAS (no "1", `lote_programas` é opcional) e, opcionalmente, as de
           CHAVES_OPCIONAIS_PERFIL_VAGAS e as de CHAVES_IGNORADAS_PERFIL_VAGAS.
    @return dict o próprio bloco, conferido.
    @throws ValueError chave de vaga fora de "1", "2" e "4", entrada sem as chaves obrigatórias ou com chave
            desconhecida, caminho vazio, `lote_rota` fora de ROTAS_LOTE, `lote_pedaco_M8B` fora da faixa do HOST ou
            `lote_prefixo_reaproveitado` diferente de "vaga".
    @llmdoc Com `vagas` = 1, os blocos "2" e "4" presentes são conferidos na forma e não alteram nada; o bloco "1"
            (PERFIL_LOTE_UMA_VAGA) leva a vaga única ao lote (`usa_perfil_lote`). O argv só é conferido
            para o perfil escolhido, no construtor do MotorReal, inclusive o `contexto=` do manifesto (T por vaga) e o
            pedaço dentro dele. As chaves de CHAVES_IGNORADAS_PERFIL_VAGAS não são lidas: nenhum SHA-256 é calculado
            nem comparado, e o `contexto` do perfil não decide nada.
    """
    if not isinstance(perfis, dict) or not perfis or not set(perfis) <= {PERFIL_LOTE_UMA_VAGA, "2", "4"}:
        raise ValueError("perfis_vagas requires an object with the keys \"1\", \"2\" and/or \"4\": %r" % (perfis,))
    aceitas = set(CHAVES_PERFIL_VAGAS) | set(CHAVES_OPCIONAIS_PERFIL_VAGAS) | set(CHAVES_IGNORADAS_PERFIL_VAGAS)
    for chave, perfil in perfis.items():
        eh_mistral5 = isinstance(perfil, dict) and perfil.get("motor_nativo") == "mistral5"
        opcionais_chave = set()
        if chave == PERFIL_LOTE_UMA_VAGA or eh_mistral5:
            opcionais_chave.add("lote_programas")
        if eh_mistral5:
            opcionais_chave.add("lote_pedaco_M8B")
        exigidas = set(CHAVES_PERFIL_VAGAS) - opcionais_chave
        if not isinstance(perfil, dict) or not exigidas <= set(perfil) or not set(perfil) <= aceitas:
            raise ValueError("perfis_vagas.%s requires the keys %s and besides them accepts only %s (optional) and %s (record, "
                             "not read)"
                             % (chave, ", ".join(c for c in CHAVES_PERFIL_VAGAS if c in exigidas),
                                ", ".join(CHAVES_OPCIONAIS_PERFIL_VAGAS + tuple(set(CHAVES_PERFIL_VAGAS) - exigidas)),
                                ", ".join(CHAVES_IGNORADAS_PERFIL_VAGAS)))
        if "motor_nativo" in perfil and perfil["motor_nativo"] not in ("mistral5",):
            raise ValueError("perfis_vagas.%s.motor_nativo accepts only 'mistral5': %r" % (chave, perfil["motor_nativo"]))
        if OPCAO_PREFIXO_LOTE in perfil and perfil[OPCAO_PREFIXO_LOTE] != PREFIXO_POR_VAGA:
            raise ValueError("perfis_vagas.%s.%s accepts only %r: %r"
                             % (chave, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA, perfil[OPCAO_PREFIXO_LOTE]))
        for nome in ("motor_dll", "manifesto_referencia", "lote_programas", "dflash2_pesos"):
            if nome in perfil and (not isinstance(perfil[nome], str) or not perfil[nome]):
                raise ValueError("perfis_vagas.%s.%s requires a non-empty path" % (chave, nome))
        if "dflash2_al_min" in perfil:
            al_min = perfil["dflash2_al_min"]
            if isinstance(al_min, bool) or not isinstance(al_min, (int, float)) or not (1.0 <= float(al_min) <= 8.0):
                raise ValueError("perfis_vagas.%s.dflash2_al_min must be between 1.0 and 8.0: %r" % (chave, al_min))
        if "lote_radix_slots" in perfil:
            r_slots = perfil["lote_radix_slots"]
            if perfil.get(OPCAO_PREFIXO_LOTE) != PREFIXO_POR_VAGA:
                raise ValueError("perfis_vagas.%s.lote_radix_slots requires %s=%r"
                                 % (chave, OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA))
            if isinstance(r_slots, bool) or not isinstance(r_slots, int) or not (0 <= r_slots <= 32):
                raise ValueError("perfis_vagas.%s.lote_radix_slots must be an integer from 0 to 32: %r" % (chave, r_slots))
        if "lote_quente_linhas" in perfil:
            q_lin = perfil["lote_quente_linhas"]
            if isinstance(q_lin, bool) or not isinstance(q_lin, int) or not (1 <= q_lin <= 100000000):
                raise ValueError("perfis_vagas.%s.lote_quente_linhas must be an integer from 1 to 100000000: %r"
                                 % (chave, q_lin))
        if "lote_kv_paginas" in perfil:
            kv_pag = perfil["lote_kv_paginas"]
            if (isinstance(kv_pag, bool) or not isinstance(kv_pag, int) or
                    (kv_pag != 0 and not (256 <= kv_pag <= 262143))):
                raise ValueError("perfis_vagas.%s.lote_kv_paginas must be 0 or an integer from 256 to 262143: %r"
                                 % (chave, kv_pag))
        if "yarn_fator" in perfil:
            yf = perfil["yarn_fator"]
            if isinstance(yf, bool) or not isinstance(yf, (int, float)) or not (1.0 <= float(yf) <= 16.0):
                raise ValueError("perfis_vagas.%s.yarn_fator must be between 1.0 and 16.0: %r" % (chave, yf))
        if "kv_cache" in perfil:
            kv_fmt = perfil["kv_cache"]
            if kv_fmt not in ("bf16", "fp8"):
                raise ValueError("perfis_vagas.%s.kv_cache accepts only 'bf16' or 'fp8': %r" % (chave, kv_fmt))
            if kv_fmt == "fp8" and perfil.get("lote_kv_paginas") == 0:
                raise ValueError("perfis_vagas.%s.kv_cache='fp8' is incompatible with lote_kv_paginas=0" % chave)
        if perfil["lote_rota"] not in ROTAS_LOTE:
            raise ValueError("perfis_vagas.%s.lote_rota accepts only %s" % (chave, ", ".join(ROTAS_LOTE)))
        if "lote_pedaco_M8B" in perfil:
            pedaco = perfil["lote_pedaco_M8B"]
            if isinstance(pedaco, bool) or not isinstance(pedaco, int):
                raise ValueError("perfis_vagas.%s.lote_pedaco_M8B must be an integer: %r" % (chave, pedaco))
            pedaco_M8B({"prefill_pedaco_M8B": str(pedaco)})
        if eh_mistral5 and perfil.get("kv_cache") != "fp8":
            raise ValueError("perfis_vagas.%s with motor_nativo='mistral5' requires kv_cache='fp8'" % chave)
    return perfis


def usa_perfil_lote(vagas: int, perfis) -> bool:
    """Diz se o motor de uma configuração roda pelo lote (`perfis_vagas["<N>"]`) ou pela sessão de uma vaga.

    @param vagas número de vagas da configuração (1, 2 ou 4).
    @param perfis valor de `perfis_vagas` (dict) ou None sem a chave.
    @return bool True com 2 ou mais vagas, e com 1 vaga quando o bloco traz o perfil "1" (PERFIL_LOTE_UMA_VAGA).
    @llmdoc Regra única do MotorReal: é por ela que o servidor escolhe o argv, a DLL e o contexto da troca. Com 2 ou
            mais vagas o perfil é obrigatório (o construtor recusa sem ele); com 1, só a presença da chave "1" muda o
            caminho.
    """
    return vagas > 1 or (isinstance(perfis, dict) and PERFIL_LOTE_UMA_VAGA in perfis)


def _conteudo_template(papel: str, conteudo) -> str | list[dict]:
    """Conteúdo de uma mensagem do contrato na forma que o chat template consome.

    @param papel papel da mensagem (já conferido em `ROLES`).
    @param conteudo texto, ou lista de partes `{"tipo": "texto", "texto"}` e `{"tipo": "midia", "midia"}`.
    @return str | list[dict] o próprio texto, ou a lista de itens `{"type": "text", "text"}` e
            `{"type": "image", "imagem": ImagemPreparada}` na ordem das partes.
    @throws ValueError conteúdo que não é texto nem lista de partes válidas, ou imagem fora de mensagem `user` ou
            `tool`.
    @llmdoc Os dois templates (Flash-Next e Qwen4) aceitam esses itens: o texto entra sem separador e cada imagem
            vira `<|vision_start|><|image_pad|><|vision_end|>`, expandido depois em `visao.montar_ids_prompt`.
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
        elif tipo == "media" and isinstance(parte.get("media"), ImagemPreparada):
            if papel not in ("user", "tool"):
                raise ValueError("images are only accepted in user and tool messages (got %s)" % papel)
            itens.append({"type": "image", "imagem": parte["media"]})
        else:
            raise ValueError("invalid content part in message %s: %r" % (papel, parte))
    return itens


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
            img = parte["media"]
            if formato == "pixtral" and getattr(img, "formato", "qwen") != "pixtral":
                total += _tokens_da_imagem(img.altura_original, img.largura_original, formato="pixtral")
            else:
                total += img.tokens
    return total


def mensagens_chatml(pedido: dict) -> list[dict]:
    """Converte sistema e mensagens do contrato para as mensagens que o chat template do checkpoint consome.

    @param pedido dict do contrato (`sistema` opcional e `mensagens` com `papel`, `conteudo` em texto ou em partes de
           texto e imagem, `chamadas` no assistente e `id_chamada` nas mensagens `tool`).
    @return list[dict] [{"role", "content"}], com a mensagem de sistema primeiro quando houver; o conteúdo em partes
            vira a lista de itens do template (`_conteudo_template`); o assistente com chamadas leva `tool_calls`
            ([{"id", "type": "function", "function": {"name", "arguments": dict}}]) e a mensagem `tool` leva
            `tool_call_id`.
    @throws ValueError papel fora de `ROLES`, conteúdo que não é texto nem partes válidas, imagem fora de `user` e
            `tool`, lista vazia ou histórico de ferramentas inválido (`validate_history`).
    @llmdoc O template é o do `tokenizer_config.json`; o servidor não inventa marcadores de papel. O template lê
            `tool_call.function.name` e percorre `arguments|items`, por isso os argumentos vão como mapeamento.
    """
    mensagens = pedido.get("messages")
    if not isinstance(mensagens, list) or not mensagens:
        raise ValueError("request without messages")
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
    validate_history(mensagens)
    for mensagem in mensagens:
        convertida = {"role": mensagem["role"], "content": _conteudo_template(mensagem["role"],
                                                                                 mensagem["content"])}
        if mensagem.get("tool_calls"):
            convertida["tool_calls"] = [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in mensagem["tool_calls"]]
        if mensagem["role"] == "tool":
            convertida["tool_call_id"] = mensagem["tool_call_id"]
        saida.append(convertida)
    return saida


def variaveis_da_geracao(variaveis_template: dict | None, preparo: PreparedTools) -> dict | None:
    """Variáveis do template para um prompt, com o raciocínio desligado na chamada forçada.

    @param variaveis_template preferências do pedido (`variaveis_template`), ou None.
    @param preparo ferramentas validadas do pedido.
    @return dict | None as preferências com `enable_thinking` falso quando há prefixo forçado; None sem preferências.
    @llmdoc Ponto único da regra, usado por `generate` e por `count_tokens`, para a contagem medir o mesmo prompt da
            geração.
    """
    variaveis = dict(variaveis_template or {})
    if preparo.prefix:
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


class TokenizadorCheckpoint(VariaveisTemplate):
    """Tokenizador e chat template reais do checkpoint, pelas funções de `napkin.server.serve_395`.

    @llmdoc Precisa dos pacotes `tokenizers` e `jinja2` (presentes no Python do Windows da bancada). O import é
            tardio: o módulo carrega sem eles e os testes injetam um tokenizador falso.
    """

    def __init__(self, pasta_pesos: str, variaveis_template: dict | None = None):
        """Abre `tokenizer.json`, lê os EOS do `generation_config.json` e guarda as variáveis do template.

        @param pasta_pesos pasta do checkpoint (tokenizer.json, tokenizer_config.json, generation_config.json).
        @param variaveis_template variáveis do template (`enable_thinking`, `reasoning_effort`); None = nenhuma,
               e o template usa os padrões dele (pensa, esforço xhigh).
        @return None
        @throws FileNotFoundError arquivos do checkpoint ausentes; ValueError EOS ausente ou esforço inválido;
                ImportError `tokenizers` ou `jinja2` ausentes.
        @llmdoc As variáveis passam por `serve_395.variaveis_template`, que recusa valor fora do contrato. Os tokens de
                visão não são exigidos aqui (`ids_visao`, tardio): o checkpoint só de texto sobe.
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
        self._tokenizador_texto_comum = carregar_tokenizador_texto_comum(pasta_pesos)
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
        """IDs do prompt com as imagens expandidas: template com `add_generation_prompt` e tokenização sem especiais
        acrescentados.

        @param mensagens lista do template ({"role", "content"}, `tool_calls` e `tool_call_id`; o conteúdo pode ser
               a lista de itens de `_conteudo_template`).
        @param variaveis_template preferências validadas para esta requisição, ou None para manter os padrões.
        @param ferramentas lista `tools` do template, ou None sem ferramentas.
        @param prefixo_resposta texto acrescentado depois do prompt de geração (começo forçado da resposta).
        @return PromptTokenizado IDs (lista nova a cada chamada), imagens com início e posição M-RoPE e o
                deslocamento do RoPE.
        @throws ValueError exceção levantada pelo template ou template que não emitiu um trio por imagem.
        @llmdoc Usa `montar_prompt` e `tokenizar` pela `visao.montar_ids_prompt`: sem imagens e sem token de visão
                escrito no texto, os IDs são os de sempre; com eles, cada imagem é expandida e os tokens de visão
                escritos pelo cliente viram texto comum. `tools` só vai ao template quando há ferramentas, porque o
                template muda o bloco de sistema com qualquer valor verdadeiro. Não guarda nada entre chamadas: quem
                evita repetir o render e a tokenização do mesmo pedido entre a conferência prévia e a geração é o
                `MotorReal` (`_prompt_do_pedido`), que guarda o prompt preparado inteiro.
        """
        variaveis = self._variaveis_efetivas(variaveis_template)
        if any(m["role"] == "system" for m in mensagens[1:]) and not self._aceita_sistema_tardio():
            mensagens = sistema_tardio_como_usuario(mensagens)

        def renderizar(mensagens_template: list[dict], ferramentas_template: list | None) -> str:
            """Texto do template para as mensagens e ferramentas dadas, com as variáveis desta requisição.

            @param mensagens_template mensagens do template.
            @param ferramentas_template lista `tools`, ou None.
            @return str texto renderizado com o prompt de geração.
            @llmdoc `tools` só entra com ferramentas (regra acima).
            """
            extras = dict(variaveis)
            if ferramentas_template:
                extras["tools"] = ferramentas_template
            return self._serve.montar_prompt(self.pasta_pesos, mensagens_template, **extras)

        return montar_ids_prompt(mensagens, renderizar, lambda texto: self._serve.tokenizar(self._tokenizador, texto),
                                 lambda texto: self._serve.tokenizar(self._tokenizador_texto_comum, texto),
                                 self.ids_visao, ferramentas, prefixo_resposta)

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
        return self._serve.tokenizar(self._tokenizador, texto)

    def tamanho_vocabulario(self) -> int:
        """Menor inteiro acima de todos os IDs do tokenizador.

        @return int limite dos IDs aceitos num prompt em IDs.
        @llmdoc Lido na primeira conclusão crua e guardado: `get_vocab` monta o dicionário inteiro.
        """
        if self._tamanho_vocabulario is None:
            self._tamanho_vocabulario = max(self._tokenizador.get_vocab(with_added_tokens=True).values()) + 1
        return self._tamanho_vocabulario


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
                if not isinstance(esf, str) or esf not in ("none", "low", "medium", "high"):
                    raise ValueError(f"invalid reasoning_effort for Tekken v15: {esf!r}")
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
        if esforco not in (None, "none", "low", "medium", "high"):
            esforco = "high"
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
        @return PromptTokenizado com `imagens` convertidas para formato `"pixtral"` e `deslocamento_rope=0`.
        """
        variaveis = self._variaveis_efetivas(variaveis_template)
        pensar = variaveis.get("enable_thinking") is not False
        esforco = variaveis.get("reasoning_effort") if pensar else None
        if esforco not in (None, "none", "low", "medium", "high"):
            esforco = "high"
        ids, imagens = self._tekken.codificar_conversa_multimodal(
            mensagens,
            ferramentas=ferramentas,
            habilitar_pensamento=pensar,
            esforco_raciocinio=esforco,
            prefixo_forcado=prefixo_resposta,
            permitir_imagens=True,
        )
        return PromptTokenizado(ids=ids, imagens=tuple(imagens), deslocamento_rope=0)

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
        @return list[int] IDs; um especial escrito no texto vira o token dele, e o `<s>` já escrito não se repete.
        """
        ids = self._tekken.encode(texto, reconhecer_especiais=True)
        return ids if ids[:1] == [self._tekken.bos_id] else [self._tekken.bos_id] + ids

    def tamanho_vocabulario(self) -> int:
        """Menor inteiro acima de todos os IDs do tokenizador.

        @return int limite dos IDs aceitos num prompt em IDs.
        """
        return self._tekken.tamanho_vocabulario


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
        if token >= self._base.tamanho_vocabulario():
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

    def __init__(self, caminho: str | None = None):
        """Prepara a posse sem abrir o recurso.

        @param caminho Caminho opcional de isolamento dos testes (None usa a trava global da GPU).
        @return None
        @llmdoc No POSIX, `caminho=None` usa `PossePOSIX(NOME_GPU)` em `$XDG_RUNTIME_DIR/napkin/`.
        """
        self.caminho = caminho if caminho is not None else NOME_GPU
        self._arquivo = None
        self._posse = None
        if os.name == 'nt':
            nome = NOME_GPU if caminho is None else NOME_GPU + '.' + os.path.normcase(os.path.abspath(caminho)).replace('\\', '/')
            self._posse = PosseWindows(nome)
        elif caminho is None:
            self._posse = PossePOSIX(NOME_GPU)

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

    @llmdoc O leitor JSON do residente troca escapes \\u por '?', então todo pedido vai em ASCII.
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

    @llmdoc Ciclo: abrir (estado limpo, pedido `motor`, `conectar`, pipes), aguardar_pronto, comandos de protocolo,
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
                Com `prefill_sessao=aberta` no argv a troca é uma sessão aberta: `em_requisicao` só fica verdadeiro
                entre o cabeçalho aceito (abrir_requisicao) e o `fim`, `linhas_aceitas` conta as linhas aceitas da
                requisição e `requisicoes` é o ordinal da próxima. As linhas do pipe de saída que não são do
                protocolo (PREFIXO_FORA_PROTOCOLO) vão todas para `caminho_fora_protocolo`, ao lado do stderr da
                troca; o erro cita só as do intervalo da falha.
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
        self.pronta = False
        self.recusa = None
        self._fio = None
        self.sessao_aberta = opcoes_argv(self.argv).get("prefill_sessao") == "aberta"
        self.em_requisicao = not self.sessao_aberta
        self.linhas_aceitas = 0
        self.requisicoes = 0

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

    def aguardar_pronto(self, prazo: float, intervalo: float = INTERVALO_SINAL_PREPARO_S) -> Iterator[None]:
        """Espera a linha nativa de prontidão do serve MTP no stderr, rendendo um sinal a cada `intervalo`.

        @param prazo segundos máximos.
        @param intervalo segundos entre sinais rendidos (para manter o cliente informado).
        @return Iterator[None] sinais enquanto espera; termina quando pronto.
        @throws ErroResidente motor saiu antes da prontidão ou prazo esgotado.
        @llmdoc A linha só existe com MTP; sem MTP no argv o chamador não espera (o motor lê a entrada quando pronto).
        """
        limite = time.monotonic() + prazo
        proximo_sinal = time.monotonic() + intervalo
        while not self.pronta:
            dados = self.caminho_stderr.read_bytes()
            if MARCA_PRONTO in dados[:dados.rfind(b"\n") + 1]:
                self.pronta = True
                return
            if self.motor_saiu():
                raise ErroResidente(self.com_saida_fora_protocolo(
                    "engine exited before it was ready: %r" % self.final, self.drenar_saida()))
            if time.monotonic() >= limite:
                raise ErroResidente("engine readiness not observed within %.0f s" % prazo)
            if time.monotonic() >= proximo_sinal:
                proximo_sinal = time.monotonic() + intervalo
                yield None
            time.sleep(0.05)

    def esperar_pronto(self, prazo: float) -> None:
        """Versão sem sinais de `aguardar_pronto`, usada para concluir o protocolo após cancelamento.

        @param prazo segundos máximos.
        @return None
        @throws ErroResidente como `aguardar_pronto`.
        @llmdoc Consome o gerador até o fim.
        """
        for _ in self.aguardar_pronto(prazo):
            pass

    def comando(self, linha: str) -> str:
        """Envia uma linha do protocolo e lê a resposta.

        @param linha comando sem a quebra de linha.
        @return str resposta sem espaços nas pontas.
        @throws ErroResidente saída do protocolo fechada (motor saiu) ou troca já recusada; RecusaMotor resposta
                `recusado <motivo>` (o motivo fica em `recusa`, salvo a recusa por requisição da sessão aberta).
        @llmdoc Uma linha por comando, flush imediato; o serve responde uma linha por comando. Depois de uma recusa
                nenhuma linha sai: a troca só aceita o EOF. Na sessão aberta, a recusa do cabeçalho ou da primeira
                linha de uma requisição (nenhuma linha dela aceita) recusa só a requisição: `recusa` fica vazio, a
                sessão volta para entre requisições e o próximo cabeçalho pode chegar. Recusa depois disso não existe
                na DLL; se vier, trava a troca como fora da sessão.
        """
        if self.recusa is not None:
            raise ErroResidente("session refused by the engine (%s): only EOF on the input is accepted" % self.recusa)
        texto = self.comando_bruto(linha)
        if texto == "recusado" or texto.startswith("recusado "):
            motivo = texto[len("recusado "):] or "no reason"
            if self.sessao_aberta and (not self.em_requisicao or not self.linhas_aceitas):
                self.em_requisicao = False
                raise RecusaMotor(motivo, por_requisicao=True)
            self.recusa = motivo
            raise RecusaMotor(self.recusa)
        if self.em_requisicao:
            self.linhas_aceitas += 1
        return texto

    def comando_bruto(self, linha: str) -> str:
        """Envia uma linha do protocolo e devolve a resposta sem interpretá-la.

        @param linha comando sem a quebra de linha.
        @return str resposta sem espaços nas pontas, inclusive `recusado ...` e `recusado_seq ...`.
        @throws ErroResidente saída do protocolo fechada (motor saiu).
        @llmdoc Base de `comando`. A troca em lote usa direto pelo CondutorLote: lá `recusado <motivo>` recusa só a
                linha e a troca segue (RESPOSTA-D15.md item 5), e quem interpreta é o `protocolo_lote`. Linha que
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
        @llmdoc Usada nos erros de saída do motor (`aguardar_pronto`, `comando_bruto`, `encerrar`). Não repete linhas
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

    def abrir_requisicao(self, total: int, reaproveitar: int = 0, fnv: int | None = None) -> int:
        """Cabeçalho `requisicao <total> [reaproveitar=<base> fnv=<hex>]` da sessão aberta (`requisicao <ordinal>`).

        @param total tokens do prompt inteiro da requisição (1 a contexto − 1, conferido pelo motor também).
        @param reaproveitar base do prefixo guardado (KVPREFIXO, múltiplo de 2048 abaixo do total) ou 0.
        @param fnv fnv1a64_ids dos `reaproveitar` ids iniciais; obrigatório com reaproveitar > 0, proibido sem ele.
        @return int ordinal da requisição na troca, igual a `requisicoes`.
        @throws ErroResidente troca que não é sessão aberta, requisição já aberta, `reaproveitar` e `fnv`
                incoerentes ou resposta fora do protocolo; RecusaMotor (por_requisicao) cabeçalho recusado (inclusive
                base ou fnv fora do prefixo guardado pelo HOST), com a sessão viva.
        @llmdoc Só depois do cabeçalho aceito a requisição conta como aberta (`em_requisicao`); a primeira linha
                dela ainda pode ser recusada sem fechar a troca. O HOST confere base e fnv contra o prefixo guardado
                ainda no cabeçalho, sem mudar estado (JUNCAO-KV-SESSAO).
        """
        if not self.sessao_aberta or self.em_requisicao:
            raise ErroResidente("request header outside the open session or with a request already open")
        if reaproveitar < 0 or bool(reaproveitar) != (fnv is not None) or reaproveitar >= total:
            raise ErroResidente("header with reaproveitar=%r and fnv=%r outside the contract" % (reaproveitar, fnv))
        cabecalho = "requisicao %d" % total
        if reaproveitar:
            cabecalho += " reaproveitar=%d fnv=%016x" % (reaproveitar, fnv)
        partes = self.comando(cabecalho).split()
        if len(partes) != 2 or partes[0] != "requisicao" or partes[1] != str(self.requisicoes):
            self.recusa = "out-of-protocol response to the header: %r" % " ".join(partes)
            raise ErroResidente(self.recusa)
        self.em_requisicao, self.linhas_aceitas = True, 0
        return self.requisicoes

    def argmax(self, linha: str) -> int:
        """Comando `passo` ou `bloco`, que respondem `argmax <id>`.

        @param linha comando completo.
        @return int argmax do último token.
        @throws ErroResidente resposta fora do protocolo; RecusaMotor resposta `recusado <motivo>` (de `comando`).
        @llmdoc Mesmo contrato do ProcessoHost._ler_argmax.
        """
        partes = self.comando(linha).split()
        if len(partes) != 2 or partes[0] != "argmax" or not partes[1].isdecimal():
            raise ErroResidente("out-of-protocol serve response: %r" % " ".join(partes))
        return int(partes[1])

    def mtp(self, ancora: int, posicao: int, limite: int) -> list[int]:
        """Comando `mtp <ancora> <posicao> <limite>`, que responde `aceitos <n> <id0> ... <id(n-1)>`.

        @param ancora último ID gerado, ainda não consumido pelo motor.
        @param posicao posição da âncora.
        @param limite máximo de tokens a comprometer, de 1 a 4.
        @return list[int] de 1 a `limite` IDs.
        @throws ErroResidente resposta fora do protocolo; ValueError limite inválido.
        @llmdoc O motor consome n entradas; a próxima chamada usa o último ID e posicao + n.
        """
        if not 1 <= limite <= LIMITE_MTP:
            raise ValueError("MTP limit outside 1..4: %r" % limite)
        partes = self.comando("mtp %d %d %d" % (ancora, posicao, limite)).split()
        if len(partes) < 3 or partes[0] != "aceitos" or not all(p.isdecimal() for p in partes[1:]):
            raise ErroResidente("out-of-protocol MTP response: %r" % " ".join(partes))
        n, *tokens = map(int, partes[1:])
        if not 1 <= n <= limite or len(tokens) != n:
            raise ErroResidente("out-of-protocol MTP count: %r" % " ".join(partes))
        return tokens

    def fim_requisicao(self) -> None:
        """Comando `fim`: encerra a requisição lógica e zera os estados do motor.

        @return None
        @throws ErroResidente motor não confirmou.
        @llmdoc Só depois do prompt inteiro consumido (o modo texto recusa antes). Na sessão aberta o `fim` confirmado
                fecha a requisição e avança o ordinal; a troca continua até o EOF.
        """
        resposta = self.comando("fim")
        if resposta != "fim":
            raise ErroResidente("engine did not confirm the end of the request: %r" % resposta)
        if self.sessao_aberta:
            self.em_requisicao, self.linhas_aceitas = False, 0
            self.requisicoes += 1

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
            (limite de saída dado por `output_budget`), `plano` de prefill (linha única do M8B ou pedaços, conforme
            `plano_prefill`), `paradas` do pedido, `raciocinio` (o prompt termina com `<think>` aberto) e `preparo`
            (ferramentas validadas, com o prefixo forçado que já está no fim de `ids`). Com imagens: `imagens`
            (`visao.ImagemNoPrompt`, com início e posição M-RoPE), `deslocamento_rope` e `chave` (chave de identidade
            do prefixo, `visao.chave_identidade`); sem imagens, vazios. `cru`: conclusão crua (`prompt` no pedido), sem
            template, raciocínio nem ferramentas. `ignorar_eos`, `usar_prefixo` e `logprobs` (None sem o pedido) vêm
            de `ignore_eos`, `cache_prompt` e `logprobs`; só o lote os atende.
    """

    ids: list
    maximo: int
    plano: list
    paradas: list
    raciocinio: bool
    preparo: PreparedTools
    imagens: tuple = ()
    deslocamento_rope: int = 0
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


class _Conducao:
    """Estado de uma requisição em curso, para concluir o protocolo se o consumidor desistir.

    @llmdoc `consumidos` conta os tokens do prompt já enviados (começa na `base` do prefixo reaproveitado);
            `fim_enviado` diz se o `fim` já saiu; `inicio` é o instante em que a requisição ganhou o motor (antes da
            tokenização), base de `duracao_ms`. `base` e `guarda` (KVPREFIXO): posição de onde o prompt segue e
            posição em que o HOST guarda o prefixo desta requisição (0 = reaproveitamento desligado).
            `preaquecimento` (E16): thread de pré-aquecimento Engram desta requisição, ou None.
    """

    def __init__(self, id_requisicao: str):
        """Zera a condução e marca o instante de início.

        @param id_requisicao ID do pedido.
        @return None
        @llmdoc Preenchido por MotorReal._conduzir.
        """
        self.inicio = time.perf_counter()
        self.id = id_requisicao
        self.sessao = None
        self.ids = []
        self.plano = []
        self.consumidos = 0
        self.indice_plano = 0
        self.fim_enviado = False
        self.concluida = False
        self.base = 0
        self.guarda = 0
        self.preaquecimento: PreaquecimentoRequisicao | None = None


class _PreaquecimentoVaga:
    """Pré-aquecimento Engram (E16) de uma requisição do lote, com a base e o plano que a vaga recebe na admissão.

    @llmdoc Criado por `MotorReal._gerar_lote` com `preaquecer_engram` ligado. Quando a requisição vai esperar a
            abertura de uma troca (nenhum condutor vivo), `antecipar` começa já o pré-aquecimento com a base 0 e o
            plano da base 0, para sobrepor os pedaços 0 e 1 ao preparo da troca, como na R2Fb (troca por requisição).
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
                o decode) e no `finally` de `_gerar_lote` (saídas antes do decode e antes da admissão), sempre pela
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


def detectar_modo_gdn_mxfp4(registro: dict | None, argv_ativo: list[str] | None) -> int:
    """Detecta o código `gdn_mxfp4` (0..6) ativo no residente ou no argv da troca.

    @param registro Dicionário lido de `compartilhado.json` (ou None).
    @param argv_ativo Lista de argumentos do motor (`argv_lote` ou `argv`), ou None.
    @return int Código numérico canônico (0=INT8 padrão, 1..6=modos MXFP4 `-fast`).
    @llmdoc Ordem de precedência igual à do `residente_pesos.hip`: primeiro opção explícita `gdn_mxfp4=` no argv,
            depois `ambiente_diagnostico.MK395_GDN_MXFP4` e metadados do registro compartilhado, senão 0.
    """
    if argv_ativo:
        valor_argv = None
        for item in argv_ativo:
            if isinstance(item, str) and item.startswith("gdn_mxfp4="):
                valor_argv = item.split("=", 1)[1]
        if valor_argv is not None:
            return interpretar_modo_gdn_mxfp4(valor_argv)
    if isinstance(registro, dict):
        amb = registro.get("ambiente_diagnostico")
        if isinstance(amb, dict) and amb.get("MK395_GDN_MXFP4") is not None:
            return interpretar_modo_gdn_mxfp4(amb.get("MK395_GDN_MXFP4"))
        contrato = registro.get("contrato_carga")
        if isinstance(contrato, dict) and contrato.get("gdn_mxfp4") is not None:
            return interpretar_modo_gdn_mxfp4(contrato.get("gdn_mxfp4"))
        for chave in ("gdn_mxfp4_modo", "gdn_mxfp4"):
            if registro.get(chave) is not None:
                return interpretar_modo_gdn_mxfp4(registro.get(chave))
    return 0


def identificar_modelo_ativo(pasta_pesos: str, motor_dll: str | None, modo: str, vagas: int, contexto_max: int,
                             rota_lote: str | None = None, modelo_id: str = MODELO_PADRAO,
                             modelo_nome_explicito: str | None = None, gdn_mxfp4_modo: int = 0) -> dict:
    """Identifica o modelo carregado a partir do `config.json` dos pesos e dos metadados da configuração.

    @param pasta_pesos Pasta do checkpoint de pesos.
    @param motor_dll Caminho da DLL ativa do motor (lote ou 1 vaga).
    @param modo Modo do motor (`lote`, `sessao_aberta`, etc.).
    @param vagas Capacidade de vagas concorrentes.
    @param contexto_max Contexto máximo por vaga em tokens.
    @param rota_lote Rota do lote (`NPU_entrada`, etc.), ou None.
    @param modelo_id Identificador lógico padrão quando o checkpoint não tem `config.json`.
    @param modelo_nome_explicito Nome explícito opcional vindo da configuração.
    @param gdn_mxfp4_modo Código `gdn_mxfp4` (0=INT8 padrão, 1..6=modo `-fast` W4A16).
    @return Dicionário estruturado descrevendo o modelo ativo (`id`, `nome`, arquitetura, dimensões, pesos, DLL e modo GDN).
    @llmdoc Lê `<pasta_pesos>/config.json` apenas uma vez na inicialização do `MotorReal`, sem tocar GPU nem
            alterar o SHA-256 de `motor-real.json`. Falha na leitura do JSON cai no fallback por caminho sem lançar.
            Quando `gdn_mxfp4_modo != 0`, o `id` e o `nome` recebem o sufixo `-fast` mantendo `familia_ui` na base.
    """
    familia = None
    arquitetura = None
    camadas = None
    oculto = None
    especialistas = None
    top_k = None
    hc_posto = None
    caminho_cfg = _caminho_leitura_local(pasta_pesos) / "config.json"
    try:
        if caminho_cfg.is_file():
            cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                familia = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None
                arqs = cfg.get("architectures")
                if isinstance(arqs, list) and arqs and isinstance(arqs[0], str):
                    arquitetura = arqs[0]
                texto_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
                if isinstance(texto_cfg.get("num_hidden_layers"), int):
                    camadas = texto_cfg["num_hidden_layers"]
                if isinstance(texto_cfg.get("hidden_size"), int):
                    oculto = texto_cfg["hidden_size"]
                if isinstance(texto_cfg.get("num_experts"), int):
                    especialistas = texto_cfg["num_experts"]
                if isinstance(texto_cfg.get("num_experts_per_tok"), int):
                    top_k = texto_cfg["num_experts_per_tok"]
                if isinstance(texto_cfg.get("hc_lowrank"), int):
                    hc_posto = texto_cfg["hc_lowrank"]
    except (OSError, ValueError, TypeError):
        pass

    texto_busca = f"{pasta_pesos or ''} {motor_dll or ''}".lower()
    if (familia == "qwen4_exp" or arquitetura == "Qwen4ExpForConditionalGeneration"
            or (camadas == 48 and oculto == 2560 and especialistas == 512)):
        id_canonico = "Qwen3.8-Flash-Next"
        nome_detectado = "Qwen3.8-Flash-Next"
    elif (familia == "qwen4_moe" or arquitetura == "Qwen4MoeForConditionalGeneration"
          or (camadas == 40 and oculto == 2048 and especialistas == 256)
          or ("qwen4" in texto_busca and "35b" in texto_busca)):
        id_canonico = "Qwen4-35B-A3B"
        nome_detectado = "Qwen4-35B-A3B"
    else:
        pasta_nome, _ = _nome_e_pasta_caminho(pasta_pesos)
        if pasta_nome and pasta_nome.lower() == "pesos":
            nome_detectado = "Qwen3.8-Flash-Next"
        else:
            nome_detectado = pasta_nome or familia or modelo_id
        id_canonico = str(nome_detectado).strip()

    modo_gdn = interpretar_modo_gdn_mxfp4(gdn_mxfp4_modo)
    nome_final = str(modelo_nome_explicito).strip() if modelo_nome_explicito else nome_detectado
    if nome_final.lower() == "mk395":
        nome_final = nome_detectado if nome_detectado.lower() != "mk395" else MODELO_PADRAO
    if id_canonico.lower() == "mk395":
        id_canonico = nome_final
    id_base = id_canonico
    if modo_gdn != 0:
        id_canonico = id_no_modo_gdn(id_base, modo_gdn)
        if not modelo_nome_explicito or nome_final.lower() == id_base.lower():
            nome_final = id_canonico
    dll_nome, dll_pasta = _nome_e_pasta_caminho(motor_dll)
    return {
        "id": id_canonico,
        "name": nome_final,
        "ui_family": id_base.lower().replace(" ", "-"),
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
        "mode": modo,
        "batch_route": rota_lote,
        "slots": vagas,
        "max_context": contexto_max,
        "gdn_mxfp4": modo_gdn != 0,
        "gdn_mxfp4_mode": modo_gdn,
    }


class MotorReal(Engine):
    """Motor sobre o residente dos pesos (canal de controle, troca, protocolo de linha do serve).

    @llmdoc Uma vaga: uma requisição por vez (trava não bloqueante, como o simulado). Lote (`vagas` 2 ou 4, ou 1 com o
            perfil "1" de `perfis_vagas`, `modo == "lote"`): `capacidade` requisições ao mesmo tempo numa troca só
            (`_gerar_lote`). Erro de pedido, de residente ou de
            motor vira evento `error`; a falha fica em `state()["real_engine"]["last_error"]`. Nada aqui encerra ou
            força o residente.
    """

    def __init__(self, configuracao: str | dict | None = None, *, compartilhado: str | None = None,
                 argv: list[str] | None = None, manifesto_referencia: str | None = None,
                 motor_dll: str | None = None,
                 diretorio_trocas: str = "dados/motor_real", prontidao_segundos: float = PRONTIDAO_PADRAO_S,
                 prazo_controle_s: float = 30.0, prazo_fim_troca_s: float = PRAZO_FIM_TROCA_PADRAO_S,
                 variaveis_template: dict | None = None, liberar_apos_ocioso_s: float | None = 300.0,
                 opcoes_acrescentadas: list[str] | None = None, intervalo_cessao_s: float | None = None,
                 modelo: str = MODELO_PADRAO, vagas: int | None = None, perfis_vagas: dict | None = None,
                 transporte=None, tokenizador=None, trava_gpu=None, sonda_fila=None):
        """Liga o motor real: lê a configuração e o argv e toma a trava da bancada.

        @param configuracao caminho de um JSON ou dict com os mesmos nomes dos parâmetros abaixo (os parâmetros
               explícitos prevalecem); aceita ainda `preaquecer_engram` (booleano, desligado por padrão, só no lote
               ou na sessão aberta M8B de uma vaga).
        @param compartilhado caminho do registro `compartilhado.json` da carga (obrigatório).
        @param argv argv do serve (`[biblioteca, chave=valor, ...]`, sem HSACO); alternativa: `manifesto_referencia`.
        @param manifesto_referencia manifesto.json de uma captura cujo `argumentos_HOST` vira o argv.
        @param motor_dll DLL do motor; padrão: a `motor_dll` do registro.
        @param diretorio_trocas pasta onde cada troca ganha seu stderr (tem de ser visível ao residente no Windows).
        @param prontidao_segundos prazo da prontidão do motor depois dos pipes conectados (só o preparo da troca;
               conta em PRONTIDAO_PADRAO_S).
        @param prazo_controle_s prazo para conseguir o canal de controle (falha se outro cliente o segura).
        @param prazo_fim_troca_s prazo da resposta final do residente depois do EOF da entrada (só o encerramento
               depois da última resposta; motivo em PRAZO_FIM_TROCA_PADRAO_S).
        @param variaveis_template variáveis do chat template (`enable_thinking`, `reasoning_effort`).
        @param liberar_apos_ocioso_s ociosidade que libera a troca, o canal e a trava da GPU; None = só em
               `shut_down()` (e o vigia da cessão fica parado).
        @param opcoes_acrescentadas opções `chave=valor` somadas ao fim do argv (vindo do manifesto ou de `argv`)
               antes da leitura das opções; serve para ligar a sessão aberta sobre o manifesto de produção
               (`prefill_sessao=aberta`, `prefill_pedaco_M8B=8192`, `prefill_prefixo_reaproveitado=sessao`).
        @param intervalo_cessao_s intervalo do vigia que cede a sessão ociosa à fila da GPU (SondaFilaGPU); None =
               sem vigia e sem sonda (comportamento anterior).
        @param modelo nome do modelo informado no estado.
        @param vagas número de vagas do start: 1 (padrão, ausente também), 2 ou 4; explícito (o `--slots` do
               `__main__`) sobrepõe a chave `vagas` da configuração.
        @param perfis_vagas perfis de lote {"1"|"2"|"4": {motor_dll, manifesto_referencia, contexto, lote_programas
               (opcional no "1"), lote_rota, lote_pedaco_M8B e, opcional, lote_prefixo_reaproveitado="vaga"}}, com as
               chaves de CHAVES_IGNORADAS_PERFIL_VAGAS aceitas e não lidas; conferido na forma sempre, obrigatório
               (com a chave do N) com 2 ou 4 e, com 1 vaga, o perfil "1" leva a vaga ao lote (`usa_perfil_lote`).
        @param transporte injeção para testes; padrão TransporteWin32 (criado na primeira troca).
        @param tokenizador injeção para testes; padrão TokenizadorCheckpoint (criado no primeiro uso).
        @param trava_gpu injeção para testes; padrão TravaGPU() nativa do Windows.
        @param sonda_fila injeção para testes: chamável sem argumentos que devolve o motivo da cessão ou None e
               levanta ErroSonda; no Windows usa SondaWindows quando `intervalo_cessao_s` está ligado.
        @return None
        @throws ValueError registro, argv ou configuração inválidos (inclusive opção acrescentada malformada ou já
                presente no argv, chave de CHAVES_SONDA_WSL sem `intervalo_cessao_s` ou com `sonda_fila` injetada,
                `vagas` fora de 1, 2 e 4, perfil de lote ausente ou malformado, pasta dos pesos
                ausente no argv e no registro, contexto ausente no argv e no registro, campo `pasta_pesos`, que deixou
                de existir); ContextoForaDaRegra (ValueError) contexto por vaga acima de 262.144 com mais de uma vaga
                ou acima do `max_position_embeddings` dos pesos do `pesos=` do argv da troca, e LimiteDosPesosIlegivel
                (ValueError) esse limite ilegível (`conferir_contexto_do_perfil`, com a mesma pasta que o catálogo
                lê); OSError arquivos ilegíveis; ErroResidente bancada ocupada (a trava da GPU está com a triagem ou uma captura): recusa
                sem esperar.
        @llmdoc O modo sai do argv: `prefill_grande=2048` com `prefill_sessao=aberta` → sessao_aberta (com
                `prefill_M8B=sim`, exige `prefill_pedaco_M8B`); `prefill_grande=2048` sem ela → troca_por_requisicao
                (que também aceita `prefill_pedaco_M8B`, com o mesmo plano em pedaços, usado como braço de troca nova
                da prova de bits da sessão); senão sessao_continua. Na sessão aberta,
                `prefill_prefixo_reaproveitado=sessao` liga o reaproveitamento do KV do prefixo (CachePrefixoSessao). Com
                `prefill_M8B=sim` (só na rota 2048) e sem pedaço no argv, o prefixo do prefill grande vai numa linha
                `bloco` única até PREFIXO_MAXIMO_BLOCO_UNICO tokens e, acima disso, em pedaços de PEDACO_M8B. O
                contexto é o do argv (sem `contexto=` no argv, o `contrato_carga.contexto` do registro; sem os dois,
                ValueError) e limita prompt mais `max_tokens`. Só é
                construído por ordem explícita (`--engine-config`), sem fallback.
                O construtor não fala com o residente; a trava é a última coisa tomada, depois de toda conferência.
                O vigia da cessão não nasce aqui: começa no primeiro `_agendar_liberacao` com política de ociosidade
                (a partida autenticada do HTTP constrói com `liberar_apos_ocioso_s=None` e só depois aplica a
                política, então a trava fica com o motor durante a conferência do residente). No lote (2 ou 4 vagas,
                ou 1 com o perfil "1") o
                topo da configuração (argv, `motor_dll`, `opcoes_acrescentadas`) continua conferido como o perfil
                de uma vaga, mas não entra no lote: a troca usa a DLL e o argv do perfil (`_iniciar_perfil_lote`),
                `contexto_max` passa a ser o T por vaga e o modo é `lote`. `preaquecer_engram` (E16) é conferido
                depois do modo; o mapa da tabela e as vistas dos shards só abrem na primeira requisição que precisar.
        """
        campos = {}
        if isinstance(configuracao, (str, os.PathLike)):
            campos = json.loads(Path(configuracao).read_text(encoding="utf-8"))
        elif isinstance(configuracao, dict):
            campos = dict(configuracao)
        elif configuracao is not None:
            raise ValueError("configuracao must be a JSON path or a dict")
        explicitos = {"compartilhado": compartilhado, "argv": argv, "manifesto_referencia": manifesto_referencia,
                      "motor_dll": motor_dll, "variaveis_template": variaveis_template,
                      "vagas": vagas, "perfis_vagas": perfis_vagas}
        campos.update({k: v for k, v in explicitos.items() if v is not None})
        conhecidos = set(explicitos) | {"diretorio_trocas", "prontidao_segundos", "prazo_controle_s",
                                        "prazo_fim_troca_s", "liberar_apos_ocioso_s", "modelo", "modelo_nome",
                                        "opcoes_acrescentadas", "intervalo_cessao_s", "preaquecer_engram"}
        conhecidos |= CHAVES_SONDA_WSL
        desconhecidos = set(campos) - conhecidos
        if desconhecidos:
            raise ValueError("unknown configuration fields: %s" % ", ".join(sorted(desconhecidos)))
        if not campos.get("compartilhado"):
            raise ValueError("MotorReal requires `compartilhado` (the resident load registry)")
        self.registro = ler_registro_compartilhado(campos["compartilhado"])
        if campos.get("argv") is not None and campos.get("manifesto_referencia") is not None:
            raise ValueError("give argv or manifesto_referencia, not both")
        if campos.get("manifesto_referencia") is not None:
            self.argv = argv_de_manifesto(campos["manifesto_referencia"])
        elif campos.get("argv") is not None:
            self.argv = list(campos["argv"])
        else:
            raise ValueError("MotorReal requires argv or manifesto_referencia")
        acrescentadas = campos.get("opcoes_acrescentadas", opcoes_acrescentadas) or []
        if not isinstance(acrescentadas, list) or not all(isinstance(a, str) and "=" in a for a in acrescentadas):
            raise ValueError("opcoes_acrescentadas requires a list of key=value strings")
        self.argv += acrescentadas  # chave repetida com o argv base cai em opcoes_argv (ValueError)
        contrato = self.registro.get("contrato_carga") or {}
        self.opcoes = opcoes_argv_serve(self.argv)
        self.motor_dll = campos.get("motor_dll") or self.registro.get("motor_dll")
        if not self.motor_dll:
            raise ValueError("motor_dll missing from the configuration and the registry")
        self.diretorio_trocas = Path(campos.get("diretorio_trocas", diretorio_trocas)).resolve()
        self.prontidao_segundos = float(campos.get("prontidao_segundos", prontidao_segundos))
        self.prazo_controle_s = float(campos.get("prazo_controle_s", prazo_controle_s))
        self.prazo_fim_troca_s = float(campos.get("prazo_fim_troca_s", prazo_fim_troca_s))
        ocioso = campos.get("liberar_apos_ocioso_s", liberar_apos_ocioso_s)
        self.liberar_apos_ocioso_s = None if ocioso is None else float(ocioso)
        cessao = campos.get("intervalo_cessao_s", intervalo_cessao_s)
        self.intervalo_cessao_s = None if cessao is None else float(cessao)
        if self.intervalo_cessao_s is not None and self.intervalo_cessao_s <= 0:
            raise ValueError("intervalo_cessao_s must be positive or None")
        chaves_sonda = sorted(c for c in CHAVES_SONDA_WSL if c in campos)
        if chaves_sonda and self.intervalo_cessao_s is None:
            raise ValueError("%s without intervalo_cessao_s: the queue probe is off and these keys would have no effect"
                             % ", ".join(chaves_sonda))
        if chaves_sonda and sonda_fila is not None:
            raise ValueError("%s with an injected sonda_fila: the injected probe does not read these keys"
                             % ", ".join(chaves_sonda))
        self.modelo = campos.get("modelo", modelo)
        var_cfg = campos.get("variaveis_template")
        if var_cfg is None:
            self.variaveis_template = {"enable_thinking": False}
        elif isinstance(var_cfg, dict) and "enable_thinking" not in var_cfg and "reasoning_effort" not in var_cfg:
            self.variaveis_template = {"enable_thinking": False, **var_cfg}
        else:
            self.variaveis_template = var_cfg
        contexto = self.opcoes.get("contexto", contrato.get("contexto"))
        if contexto is None:
            raise ValueError("context missing: no contexto= in the argv and no contrato_carga.contexto in the registry")
        self.contexto_max = int(contexto)
        self.capacidade = campos.get("vagas", 1)
        if (isinstance(self.capacidade, bool) or not isinstance(self.capacidade, int)
                or self.capacidade not in VAGAS_ACEITAS):
            raise ValueError("vagas accepts only %s: %r" % (", ".join(map(str, VAGAS_ACEITAS)), self.capacidade))
        perfis = conferir_perfis_vagas(campos["perfis_vagas"]) if "perfis_vagas" in campos else None
        eh_lote = usa_perfil_lote(self.capacidade, perfis)
        self.mtp = eh_lote or all(self.opcoes.get(chave) for chave in CHAVES_MTP)
        if self.opcoes.get("prefill_grande") == str(BLOCO_EXTERNO):
            self.modo = "open_session" if "prefill_sessao" in self.opcoes else "session_per_request"
            self.prefill_m = BLOCO_EXTERNO
            if not self.mtp:
                raise ValueError("serve text route prefill_grande=2048 requires the three MTP pairs in the argv")
        elif "prefill_grande" in self.opcoes:
            raise ValueError("prefill_grande is accepted only with 2048 (text route)")
        elif "prefill_sessao" in self.opcoes:
            raise ValueError("prefill_sessao=aberta requires prefill_grande=2048 (text route)")
        else:
            self.modo = "continuous_session"
            formas = [m for m in BLOCOS_MKG1 if self.opcoes.get("prefill%d" % m) and self.opcoes.get("manifesto%d" % m)]
            self.prefill_m = max(formas) if formas else 1
        self.bloco_unico = "prefill_M8B" in self.opcoes
        if self.bloco_unico and (self.opcoes["prefill_M8B"] != "sim" or self.modo == "continuous_session"):
            raise ValueError("prefill_M8B accepts only sim, with prefill_grande=2048 (text route)")
        self.pedaco = 0
        if "prefill_pedaco_M8B" in self.opcoes:
            if not self.bloco_unico or not self.opcoes["prefill_pedaco_M8B"].isdecimal():
                raise ValueError("prefill_pedaco_M8B requires prefill_M8B=sim and a decimal")
            self.pedaco = int(self.opcoes["prefill_pedaco_M8B"])
            plano_prefill(1, BLOCO_EXTERNO, True, self.pedaco)  # confere a forma do pedaço antes da trava
        if self.modo == "open_session" and self.bloco_unico and not self.pedaco:
            raise ValueError("open session with prefill_M8B=sim requires prefill_pedaco_M8B (arena fixed at the chunk)")
        # JUNCAO-KV-SESSAO: reaproveitamento do KV do prefixo só na sessão aberta (opcoes_argv_serve já exige).
        self.reaproveitar_prefixo = self.opcoes.get("prefill_prefixo_reaproveitado") == "sessao"
        self._cache_prefixo = CachePrefixoSessao()
        self.argv_lote = self.motor_dll_lote = self.rota_lote = None
        # Tokens de imagem por requisição que a troca em lote aceita (`imagem_linhas_max=<N>`); None = sem imagem.
        self.imagem_linhas_max: int | None = None
        self.pedaco_lote = 0
        self.politica_lote_npu = POLITICA_LOTE_NPU_PADRAO
        self._opcoes_retiradas_lote = []
        if eh_lote:
            self._iniciar_perfil_lote(perfis)
        elif transporte is None:
            raise ValueError(
                f"real engine without HSACO requires batch mode (`perfis_vagas` with `serve_lote`); "
                f"the legacy mode {self.modo!r} without batch is refused by the HOST"
            )
        # Fonte única da pasta dos pesos (tokenizador, modelo ativo e pré-aquecimento do Engram): o pesos= do argv que
        # vai à troca (o do perfil de lote); sem pesos= no argv, o `contrato_carga.pesos` do registro.
        opcoes_troca = opcoes_argv(self.argv_lote) if self.modo == "batch" else self.opcoes
        self.pasta_pesos = opcoes_troca.get("pesos") or contrato.get("pesos")
        if not self.pasta_pesos:
            raise ValueError("weights folder missing: no pesos= in the session argv and no contrato_carga.pesos in the registry")
        # Regra do contexto com a mesma pasta que o catálogo lê (o `pesos=` do argv da troca), sem o contrato da carga.
        usa_pool = self.modo == "batch" and opcoes_troca.get("lote_kv_paginas") != "0" and self._motor_nativo != "mistral5"
        yarn_fator = float(opcoes_troca.get("yarn_fator", "1.0"))
        conferir_contexto_do_perfil(self.capacidade, self.contexto_max, opcoes_troca.get("pesos"),
                                    pool_compartilhado=usa_pool, yarn_fator=yarn_fator)
        self.preaquecer_engram =campos.get("preaquecer_engram", False)
        if type(self.preaquecer_engram) is not bool:
            raise ValueError("preaquecer_engram requires a boolean")
        if self.preaquecer_engram and self.modo != "batch" and (self.modo != "open_session" or not self.bloco_unico):
            raise ValueError("preaquecer_engram requires the batch or the M8B open session")
        self._preaquecimento_engram: PreaquecimentoEngram | None = None
        self._trava_preaquecimento = threading.Lock()
        self._trava_lote = threading.Lock()
        self._condutor = None
        self._sessao_lote = None
        self._abertura_lote = None
        self._ativas_lote = 0
        self._secoes_imagem = 0
        # Contadores do prefixo por vaga das trocas em lote já encerradas (o condutor vivo soma os dele no estado).
        self._prefixo_lote_acumulado = {"reuses": 0, "reused_tokens": 0, "invalidations": 0,
                                        "radix_cross_slot_reuses": 0, "last_invalidation_reason": None}
        self._transporte = transporte
        self._tokenizador = tokenizador
        self._preparados: dict[str, _PromptPreparado] = {}
        self._trava_preparados = threading.Lock()
        self._trava_geracao = threading.Lock()
        self._trava_estado = threading.Lock()
        self._sessao = None
        self._temporizador = None
        self._trocas = 0
        if sonda_fila is not None:
            self._sonda_fila = sonda_fila
        elif self.intervalo_cessao_s is not None and os.name == 'nt':
            self._sonda_fila = SondaWindows()
        elif self.intervalo_cessao_s is not None and any(k.startswith("sonda_wsl_") for k in campos):
            self._sonda_fila = SondaFilaGPU(
                prazo_s=campos.get("sonda_wsl_prazo_s", 15.0),
                tentativas=campos.get("sonda_wsl_tentativas", 3),
                espera_entre_tentativas_s=campos.get("sonda_wsl_espera_s", 0.5),
                modo=campos.get("sonda_wsl_modo", "processo"),
            )
        elif self.intervalo_cessao_s is not None:
            self._sonda_fila = SondaPOSIX()
        else:
            self._sonda_fila = None
        self._vigia = None
        self._parar_vigia = threading.Event()
        self._estado = {"state": "idle", "context_used": 0, "current_request": None}
        self._detalhe = {"mode": self.modo, "session": "absent", "switch": None,
                         "resident_pid": self.registro["identidade_servidor_controle"]["PID"],
                         "contaminated": None, "last_error": None, "stderr": None, "gpu_lock": False,
                         "requests_in_switch": 0, "release_after_idle_s": self.liberar_apos_ocioso_s,
                         "yield_interval_s": self.intervalo_cessao_s, "yield": None}
        if self.argv_lote is not None:
            self._detalhe.update({"batch_route": self.rota_lote, "batch_removed_options": self._opcoes_retiradas_lote,
                                  "juxtaposed_programs": None})
        self._modelo_ativo = identificar_modelo_ativo(
            pasta_pesos=self.pasta_pesos,
            motor_dll=self.motor_dll_lote or self.motor_dll,
            modo=self.modo,
            vagas=self.capacidade,
            contexto_max=self.contexto_max,
            rota_lote=self.rota_lote,
            modelo_id=self.modelo,
            modelo_nome_explicito=campos.get("modelo_nome"),
            gdn_mxfp4_modo=detectar_modo_gdn_mxfp4(self.registro, self.argv_lote or self.argv),
        )
        if (not self.modelo or self.modelo in (MODELO_PADRAO, "mk395")
                or (self._modelo_ativo["gdn_mxfp4"]
                    and self.modelo.strip().lower() == self._modelo_ativo["ui_family"])):
            self.modelo = self._modelo_ativo["id"]
        em_lote = self.modo == "batch"
        self.capabilities = Capabilities(
            slots=self.capacidade, max_context=self.contexto_max,
            media=frozenset({"image"} if self.imagem_linhas_max is not None else ()),
            parameters=frozenset({"top_p", "top_k", "seed", "thinking_budget", "anti_loop"}
                                 | ({"ignore_eos", "cache_prompt"} if em_lote else set())),
            default_thinking=self.variaveis_template.get("enable_thinking") is not False,
            max_media_tokens=self.imagem_linhas_max, raw_prompt=em_lote,
            # O motor nativo do Mistral 5 não devolve os logits pelo protocolo do lote.
            max_logprobs=LOGPROBS_MAXIMO if em_lote and self._motor_nativo != "mistral5" else 0)
        self._trava_gpu = trava_gpu if trava_gpu is not None else TravaGPU()
        self._garantir_trava()
        self._agendar_liberacao()

    # ------------------------------------------------------------------ interface Motor

    def state(self) -> dict:
        """Estado instantâneo, seguro para outra thread.

        @return dict do contrato com `slots` e `real_engine` com modo, sessão (ausente|preparando|pronta), troca, PID
                do residente, contaminação vista, último erro, política de ociosidade vigente, intervalo do vigia e a
                última cessão à fila da GPU (`yield`: motivo e instante, zerada quando uma troca nova abre);
                `prefix_cache` do CachePrefixoSessao (prefixo_kv.py). No lote, o de `_estado_lote`.
        @llmdoc Durante o preparo de uma troca nova o estado é `queued` e `real_engine.session="preparing"` (PLANO §2.3,
                passo 6); com o motor pronto, `reading` e depois `generating`. O cache de prefixo só fica disponível com
                `prefill_prefixo_reaproveitado=sessao` na sessão aberta (MOTIVO_SEM_CACHE_PREFIXO fora disso); com ele,
                `prefix_cache.mode` é `session` e `origin` diz a opção do argv que o ligou (None sem o cache). Com uma
                vaga fora do lote o dicionário é o da E17-R2 mais `slots` (1); no lote de uma vaga (perfil "1") é o
                do lote, com `slots` 1.
        """
        if self.modo == "batch":
            return self._estado_lote()
        with self._trava_estado:
            atual = self._estado["current_request"]
            return {"state": self._estado["state"], "queue": 0, "context_used": self._estado["context_used"],
                    "max_context": self.contexto_max, "model": self.modelo,
                    "model_name": self._modelo_ativo["name"], "active_model": dict(self._modelo_ativo),
                    "gdn_mxfp4": self._modelo_ativo["gdn_mxfp4"], "gdn_mxfp4_mode": self._modelo_ativo["gdn_mxfp4_mode"],
                    "slots": self.capacidade,
                    "current_request": dict(atual) if atual else None, "real_engine": dict(self._detalhe),
                    "prefix_cache": dict(self._cache_prefixo.estado(
                        self.reaproveitar_prefixo, None if self.reaproveitar_prefixo else MOTIVO_SEM_CACHE_PREFIXO),
                        mode="session" if self.reaproveitar_prefixo else None,
                        origin="argv prefill_prefixo_reaproveitado=sessao" if self.reaproveitar_prefixo else None)}

    def model_metadata(self) -> dict:
        """Campos de modelo do `state()`, sem montar o estado inteiro.

        @return@return dict com `model`, `model_name`, `active_model` (cópia) e `max_context`, com os mesmos valores que
                `state()` devolve nessas chaves, com uma vaga ou no lote.
        @llmdoc Lido pelo servidor a cada pedido OpenAI e a cada
                `/v1/messages` com `model: "mk395"`. Os quatro valores são fixados no construtor, então a leitura não
                toma `_trava_estado` nem a condição do condutor do lote, que `_estado_lote` toma duas vezes.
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

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> ImagemPreparada:
        """Decodifica e prepara uma imagem do pedido no formato do modelo servido.

        @param media_item imagem já conferida pelo servidor.
        @param budget orçamento de mídia do pedido.
        @return ImagemPreparada só com o cabeçalho lido quando o pedido é uma contagem.
        @throws ErroImagem imagem que não pode ser lida; InvalidRequest acima dos limites.
        """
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

    def generate(self, request: dict) -> Iterator[dict]:
        """Atende um pedido pelo residente e devolve os eventos em fluxo.

        @param request dict do contrato.
        @return Iterator[dict] inicio, fase lendo (progresso), fase gerando, raciocinio, texto, chamada, fim; ou erro
                como último.
        @throws Nenhuma: falhas viram evento `error`.
        @llmdoc Fechar o gerador no meio não deixa o motor fora do protocolo: o prompt é concluído e o `fim` é
                enviado antes de liberar (custo: o restante do prefill). Com `<think>` aberto no prompt, o raciocínio
                sai em eventos `thinking` (`split_thinking`, dentro de `parse_events`); a chamada
                forçada desliga o raciocínio do template. InvalidRequest (recusa antes da troca) sai como `error` com
                `pedido_invalido=True` e deixa o motor `ocioso`. RecusaMotor (`recusado` do motor) só sai assim se a
                troca terminou limpa; se o encerramento falhou, o motor fica em `erro` e o evento é o `erro` comum,
                com a mensagem do encerramento. No lote, o pedido vai a uma vaga (`_gerar_lote`), com o mesmo
                envoltório de ferramentas por requisição.
        """
        if self.modo == "batch":
            yield from self._gerar_lote(request)
            return
        if not self._trava_geracao.acquire(blocking=False):
            yield {"type": "error", "message": "engine busy: the server core must queue requests"}
            return
        conducao = _Conducao(str(request.get("id") or "req_real"))
        falha = None
        try:
            self._cancelar_temporizador()
            try:
                prompt = self._prompt_do_pedido(request)
                yield from parse_events(self._conduzir(prompt, conducao), prompt.preparo, prompt.raciocinio,
                                               format_=self._formato_modelo())
            except GeneratorExit:
                self._concluir_apos_interrupcao(conducao)
                raise
            except Exception as erro:
                falha = erro
                self._concluir_apos_interrupcao(conducao, falha)
                mensagem = "%s: %s" % (type(falha).__name__, falha)
                if isinstance(falha, RecusaMotor) and self.state()["state"] == "error":
                    mensagem = "%s; %s" % (mensagem, self._detalhe["last_error"])
                    falha = ErroResidente(mensagem)
                if isinstance(falha, InvalidRequest):
                    self._atualizar(state="idle", current_request=None, context_used=0)
                elif isinstance(falha, BancadaOcupada) and self._detalhe["contaminated"] is not True:
                    self._atualizar(state="idle", current_request=None, context_used=0)
                else:
                    self._marcar_erro(mensagem)
        finally:
            self._encerrar_preaquecimento(conducao)
            with self._trava_estado:
                if falha is None and self._estado["state"] != "error":
                    self._estado.update(state="idle", context_used=0, current_request=None)
            self._agendar_liberacao()
            self._trava_geracao.release()
        if isinstance(falha, InvalidRequest):
            yield falha.event()
        elif falha is not None:
            yield {"type": "error", "message": mensagem}

    def start_engine(self) -> dict:
        """Abre, a pedido, a troca (sessão da DLL sobre o residente) do perfil de vagas carregado.

        @return dict `{"fase": "ready"}` com a troca pronta; `{"fase": "deferred", "motivo"}` quando a fila da GPU
                pediu a bancada (a troca fica para o primeiro pedido); `{"fase": "failed", "erro"}` quando a abertura
                falhou (o motor fica em `erro`, como no primeiro pedido); `{"fase": "not_applicable", "motivo"}` na
                troca por requisição, cujo argv depende do tamanho de cada prompt.
        @throws Nenhuma: falhas viram a fase devolvida e ficam em `state()`.
        @llmdoc Mesmo caminho do primeiro pedido, sem caminho paralelo: no lote, `_garantir_lote` (a requisição que
                chegar durante a abertura espera a mesma abertura); com uma vaga, `_sessao_para` mais a prontidão
                nativa, sob a trava de geração (a fila do núcleo segura os pedidos atrás desta partida). Conta como
                atividade: cancela a liberação por ociosidade antes e a reagenda no fim, então a trava da GPU e a troca
                seguem a política de sempre (`liberar_apos_ocioso_s` e a cessão do vigia à fila da GPU, que fecha a
                troca ociosa quando uma admissão `--GPU` espera). Chamada pelo servidor antes de atender e na rota
                `POST /api/motor/iniciar`; com a troca já aberta, volta `ready` sem abrir outra.
        """
        if self.modo == "batch":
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
        if self.modo == "session_per_request":
            return {"phase": "not_applicable",
                    "reason": "this engine opens one session per request (the argv depends on the prompt size)"}
        with self._trava_geracao:
            self._cancelar_temporizador()
            try:
                self._atualizar(state="queued")
                sessao = self._sessao_para(0, 0)
                if self.mtp:
                    sessao.esperar_pronto(self.prontidao_segundos)
                self._atualizar(state="idle", detalhe={"session": "ready", "last_error": None})
                return {"phase": "ready"}
            except BancadaOcupada as erro:
                self._atualizar(state="idle")
                return {"phase": "deferred", "reason": str(erro)}
            except Exception as erro:
                sessao, self._sessao = self._sessao, None
                if sessao is not None:
                    sessao.fechar()
                self._atualizar(detalhe={"session": "absent"})
                mensagem = "engine start: %s: %s" % (type(erro).__name__, erro)
                self._marcar_erro(mensagem)
                return {"phase": "failed", "error": mensagem}
            finally:
                self._agendar_liberacao()

    def shut_down(self) -> dict | None:
        """Encerra a troca aberta (EOF do protocolo), devolve o canal ao residente e solta a trava da GPU.

        @return dict resposta final da troca, ou None sem sessão aberta.
        @throws ErroResidente troca terminou fora do contrato: a trava da GPU continua tomada, porque o estado da
                GPU é desconhecido; ela cai com o fim do processo do servidor.
        @llmdoc Espera a requisição em curso terminar. Nunca envia `encerrar`: o residente continua com os pesos. Para
                o vigia da cessão antes de liberar e fecha a sonda se ela tiver `fechar` (SondaFilaGPU.fechar: tem
                prazo, não espera a política de retentativa do vigia e é terminal). Com a SondaFilaGPU, a troca nova
                pedida depois do `shut_down()` é recusada com BancadaOcupada e o motivo "sonda da fila fechada". No
                lote, recusa com
                ErroResidente se ainda houver vaga ocupada. Fecha as vistas do Engram (E16), se abertas, só depois de
                liberar a troca.
        """
        self._parar_vigia.set()
        fechar_sonda = getattr(self._sonda_fila, "fechar", None)
        if callable(fechar_sonda):
            fechar_sonda()
        if self.modo == "batch":
            with self._trava_lote:
                self._cancelar_temporizador()
                final = self._liberar_lote()
                self._fechar_preaquecimento()
                self._soltar_trava()
                limpar_cache_imagens()
                return final
        with self._trava_geracao:
            self._cancelar_temporizador()
            final = self._liberar_sessao()
            self._fechar_preaquecimento()
            self._soltar_trava()
            limpar_cache_imagens()
            return final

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
            if (pasta / "tekken.json").is_file() and not (pasta / "tokenizer.json").is_file():
                self._tokenizador = TokenizadorTekkenCheckpoint(self.pasta_pesos, self.variaveis_template)
            else:
                self._tokenizador = TokenizadorCheckpoint(self.pasta_pesos, self.variaveis_template)
        return self._tokenizador

    def _formato_modelo(self) -> str:
        """Formato de tags de raciocínio e chamadas de ferramenta do modelo (`"qwen"` ou `"mistral"`).

        @return str `"mistral"` para checkpoints Tekken v15 / motor nativo Mistral 5; `"qwen"` nos demais.
        """
        tok = self._tokenizador
        if tok is not None and getattr(tok, "formato_ferramentas", None) in ("qwen", "mistral"):
            return str(tok.formato_ferramentas)
        if getattr(self, "_motor_nativo", None) == "mistral5":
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

    def _atualizar(self, **campos) -> None:
        """Atualiza o estado sob a trava.

        @param campos chaves do estado; `requisicao` mescla em `requisicao_atual`; `detalhe` mescla em motor_real.
        @return None
        @llmdoc Único ponto de escrita do estado.
        """
        with self._trava_estado:
            requisicao = campos.pop("requisicao", None)
            detalhe = campos.pop("detalhe", None)
            self._estado.update(campos)
            if requisicao is not None:
                self._estado["current_request"] = {**(self._estado["current_request"] or {}), **requisicao}
            if detalhe is not None:
                self._detalhe.update(detalhe)

    def _marcar_erro(self, mensagem: str) -> None:
        """Põe o motor em `erro` com a mensagem e ecoa a falha fatal no stderr do console.

        @param mensagem texto do erro.
        @return None
        @llmdoc O próximo pedido tenta de novo; a conferência de `estado` do residente recusa se ele contaminou. O
                prefixo guardado é esquecido: depois de um erro o estado da troca não é confiável. O eco em
                `sys.stderr` garante visibilidade imediata no console do `napkin serve` sem exigir inspeção manual
                dos logs em `dados/motor/trocas`.
        """
        self._cache_prefixo.invalidar("error")
        self._atualizar(state="error", current_request=None, context_used=0, detalhe={"last_error": mensagem})
        try:
            print(f"napkin: engine exchange error: {mensagem}", file=sys.stderr, flush=True)
        except OSError:
            pass

    def _nova_sessao(self, argv: list[str], motor_dll: str) -> SessaoTroca:
        """Cria e abre uma troca.

        @param argv argv completo da troca.
        @param motor_dll DLL da troca: a de uma vaga (`motor_dll`) ou a do perfil de lote (`motor_dll_lote`).
        @return SessaoTroca aberta (pipes conectados, motor preparando).
        @throws ErroResidente/RuntimeError/OSError da abertura; a sessão parcial é fechada.
        @llmdoc Cada troca ganha um stderr novo em `diretorio_trocas`. Troca nova não tem prefixo guardado: o cache
                de prefixo é esquecido antes de abri-la. Com a sonda da fila ligada (E17), troca nova só abre sem
                rodada da GPU pedindo a bancada; com sinal, ou com a sonda em falha também na releitura imediata
                (`_consultar_sonda`), é BancadaOcupada (o motor volta a `ocioso`, sem `erro`), a favor da fila.
        """
        self._cache_prefixo.invalidar("new_exchange")
        if self._sonda_fila is not None:
            motivo = self._consultar_sonda()
            if motivo is not None:
                raise BancadaOcupada("bench yielded to the GPU queue: %s; real engine refused" % motivo)
            self._atualizar(detalhe={"yield": None})
        self._garantir_trava()
        self._trocas += 1
        rotulo = "servidor-http-%s-%d" % (time.strftime("%Y%m%d-%H%M%S"), self._trocas)
        caminho = self.diretorio_trocas / rotulo / "stderr-HOST.bin"
        sessao = SessaoTroca(self._obter_transporte(), self.registro, motor_dll, argv, caminho, rotulo,
                             self.prazo_controle_s)
        self._atualizar(detalhe={"session": "preparing", "stderr": str(caminho)})
        try:
            sessao.abrir()
        except BaseException:
            sessao.fechar()
            self._atualizar(detalhe={"session": "absent"})
            raise
        estado_residente = sessao.respostas[0]
        self._atualizar(detalhe={"switch": sessao.troca, "contaminated": estado_residente.get("contaminado"),
                                 "requests_in_switch": 0})
        return sessao

    def _sessao_para(self, total: int, maximo: int) -> SessaoTroca:
        """Sessão que atenderá um prompt de `total` tokens.

        @param total tamanho do prompt.
        @param maximo limite de saída já conferido por `output_budget` (vai à preparação textual).
        @return SessaoTroca aberta.
        @throws os de _nova_sessao e de preparar_comando_texto.
        @llmdoc Contínua e aberta: reaproveitam a troca aberta (a aberta com o argv inteiro, NPU incluída, porque o
                tamanho só chega no cabeçalho de cada requisição). Por requisição: argv com
                `prefill_prompt_tokens=<total>` e, com `prefill_M8B=sim`, sem pedaço no argv base e prefixo acima de
                PREFIXO_MAXIMO_BLOCO_UNICO (`usa_pedacos_M8B`), também `prefill_pedaco_M8B=<PEDACO_M8B>`, a mesma
                decisão do plano. Sem prefixo 2048, a rota é GPU e não tem densa cedida à NPU para o preparo B. Com
                até 2048 tokens, a DLL não reserva bancos de estacionamento. Sem bloco externo, a abertura é pelo
                passo M1.
        """
        if self.modo in ("continuous_session", "open_session"):
            if self._sessao is None or self._sessao.motor_saiu():
                if self._sessao is not None:
                    self._sessao.fechar()
                self._sessao = self._nova_sessao(self.argv, self.motor_dll)
            return self._sessao
        from napkin.server import serve_395

        argv, bloco, _rota = serve_395.preparar_comando_texto(self.argv, total, maximo, BLOCO_EXTERNO, True)
        if bloco != BLOCO_EXTERNO:
            raise ErroResidente("text preparation did not select the 2048 route")
        opcoes_incompativeis = set()
        if total < BLOCO_EXTERNO:
            opcoes_incompativeis.add("prefill_preparo_B")
        if total <= BLOCO_EXTERNO:
            opcoes_incompativeis.add("prefill_estacionamento")
        if total < CAUDA_EXTERNA_MINIMA:
            opcoes_incompativeis.add("prefill_zeragem")
        argv = [argumento for argumento in argv if argumento.partition("=")[0] not in opcoes_incompativeis]
        if self.bloco_unico and not self.pedaco and usa_pedacos_M8B(total):
            argv.append("%s=%d" % (OPCAO_PEDACO_M8B, PEDACO_M8B))
        return self._nova_sessao(argv, self.motor_dll)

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
        preparo = prepare_tools(pedido, format_=self._formato_modelo())
        cru = pedido.get("prompt")
        if cru is not None:
            if isinstance(cru, str):
                return tokenizador.ids_texto(cru), None, preparo, False
            limite = tokenizador.tamanho_vocabulario()
            fora = next((i for i in cru if type(i) is not int or not 0 <= i < limite), None)
            if fora is not None:
                raise ValueError("prompt token id outside the vocabulary (0 to %d): %r" % (limite - 1, fora))
            return list(cru), None, preparo, False
        variaveis = variaveis_da_geracao(pedido.get("template_variables"), preparo)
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
        @return _PromptPreparado ids, limite de saída, plano de prefill, paradas, raciocínio aberto e ferramentas.
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos, prompt vazio ou erro do
                template; InvalidRequest prompt mais `min(max_tokens, MAX_OUTPUT)` acima do contexto
                (`context_exceeded` em `output_budget`).
        @llmdoc Ponto único das recusas que só dependem do tamanho do prompt: usado por `check_request` (antes da
                fila e da resposta HTTP) e por `generate` (antes do `start`, pelo `_prompt_do_pedido`, só quando a
                conferência não guardou o prompt do mesmo pedido). Preferências de raciocínio, se presentes,
                valem apenas para este prompt; a chamada forçada as desliga (`variaveis_da_geracao`), e o prefixo
                dela entra no prompt tokenizado. Com o reaproveitamento do prefixo ligado, o plano é o da base 0 com a
                linha cortada na guarda; a base real só é decidida na condução (`_conduzir`). No lote, o plano é o do
                `PlanoTextoLote` do HOST (pedaços de `prefill_pedaco_M8B` do perfil) e a recusa de contexto cita o
                contexto por vaga e o número de vagas; com o prefixo por vaga, o plano é o da base 0 com a linha
                cortada na guarda (só conferência: a base e o plano efetivos saem da admissão no condutor). As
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
        if self.modo == "batch" and self.reaproveitar_prefixo:
            plano = [n for _posicao, n in plano_prefill_reaproveitado(
                len(ids), 0, self.pedaco_lote, getattr(self, "_motor_nativo", None) == "mistral5")]
        elif self.modo == "batch":
            plano = plano_prefill(len(ids), BLOCO_EXTERNO, True, self.pedaco_lote)
        else:
            plano = (self._plano_reaproveitado(len(ids), 0) if self.reaproveitar_prefixo else
                     plano_prefill(len(ids), self.prefill_m, self.bloco_unico, self.pedaco))
        try:
            limite = output_budget(len(ids), maximo, self.capabilities)
        except InvalidRequest as recusa:
            if self.capacidade == 1 or recusa.refusal != REFUSAL_CONTEXT_EXCEEDED:
                raise
            raise InvalidRequest(REFUSAL_CONTEXT_EXCEEDED, "%s (per-slot context of %d tokens with %d slots)"
                                 % (recusa, self.contexto_max, self.capacidade),
                                 tokens_needed=recusa.tokens_needed) from recusa
        anti_loop = pedido.get("anti_loop") is not False
        tb = pedido.get("thinking_budget")
        thinking_budget = int(tb) if isinstance(tb, int) and not isinstance(tb, bool) and tb > 0 else None
        temp_bruta = pedido.get("temperature")
        temperatura = (float(temp_bruta)
                       if isinstance(temp_bruta, (int, float)) and not isinstance(temp_bruta, bool)
                       and float(temp_bruta) >= TEMPERATURA_MINIMA_ESTOCASTICA
                       else 0.0)
        if temperatura > 100.0:
            raise ValueError("temperature above the engine limit (100): %r" % (temp_bruta,))
        top_p_bruto = pedido.get("top_p")
        top_p = float(top_p_bruto) if isinstance(top_p_bruto, (int, float)) and not isinstance(top_p_bruto, bool) and 0.0 < float(top_p_bruto) <= 1.0 else 1.0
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
                                    imagens=tokenizado.imagens, deslocamento_rope=tokenizado.deslocamento_rope,
                                    chave=chave_identidade(ids, tokenizado.imagens),
                                    anti_loop=anti_loop, thinking_budget=thinking_budget,
                                    temperatura=temperatura, top_p=top_p, top_k=top_k, seed=seed, **opcoes_lote)
        return _PromptPreparado(ids=ids, maximo=limite, plano=plano, paradas=paradas,
                                raciocinio=raciocinio, preparo=preparo,
                                anti_loop=anti_loop, thinking_budget=thinking_budget,
                                temperatura=temperatura, top_p=top_p, top_k=top_k, seed=seed, **opcoes_lote)

    def _exigir_visao(self, tokens_imagem: int) -> None:
        """Recusa o pedido com imagem quando esta configuração do motor não lê imagem ou não cabe tantas.

        @param tokens_imagem tokens `<|image_pad|>` do prompt (soma das imagens).
        @return None quando o modo é o lote, o argv da troca traz `imagem_linhas_max=<N>` e as imagens cabem em N.
        @throws InvalidRequest `vision_missing` fora do lote (os modos de uma vaga só levam texto) ou com o argv da
                troca sem `imagem_linhas_max`; `media_exceeded` com mais de N tokens de imagem.
        @llmdoc A capacidade vem do argv que o servidor monta (`protocolo_lote.linhas_imagem_max`), conhecida antes de
                abrir a troca: o pedido que a troca recusaria nunca chega a ela. A imagem nunca é descartada em
                silêncio.
        """
        if self.modo != "batch":
            raise InvalidRequest(REFUSAL_VISION_MISSING, "images need the batch engine with the vision tower; this "
                                                       "engine runs in mode %s and only reads text" % self.modo)
        if self.imagem_linhas_max is None:
            raise InvalidRequest(REFUSAL_VISION_MISSING, "the loaded engine profile has no vision support (its argv "
                                                       "has no imagem_linhas_max); images are not supported yet")
        if tokens_imagem > self.imagem_linhas_max:
            raise InvalidRequest(REFUSAL_MEDIA_EXCEEDED, "the images of this request take %d tokens, above the "
                                                         "engine limit of %d image tokens per request; send fewer or "
                                                         "smaller images" % (tokens_imagem, self.imagem_linhas_max))

    def formato_visao(self) -> str:
        """Formato de pré-processamento de imagem do modelo servido (`"pixtral"` para Mistral 5; `"qwen"` nos demais).

        @return str `"pixtral"` ou `"qwen"`.
        @llmdoc Consultado por `prepare_media` e por `_tokenizar_pedido`.
        """
        return "pixtral" if self._formato_modelo() == "mistral" else "qwen"

    def _publicar_imagens(self, prompt: _PromptPreparado, base: int) -> tuple[SecaoMemoria | None, tuple]:
        """Põe os pixels das imagens fora da base numa seção de memória compartilhada e monta as linhas `imagem`.

        @param prompt prompt preparado com imagens.
        @param base base efetiva da sequência (a da admissão, ou 0 na readmissão sem prefixo).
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
                    ordinal = self._secoes_imagem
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
                depende só do pedido e da configuração fixada no construtor (modo, vagas, plano, contexto, variáveis
                do template), e a chave é a forma exata do pedido, então o prompt guardado é o que a preparação daria
                agora. Pedido sem conferência prévia, conferido com outra forma ou já fora do guarda é preparado como
                antes.
        """
        chave = _chave_pedido(pedido)
        with self._trava_preparados:
            prompt = self._preparados.pop(chave, None)
        return prompt if prompt is not None else self._preparar_prompt(pedido)

    def _plano_reaproveitado(self, total: int, base: int) -> list[int]:
        """Tamanhos dos comandos de prefill a partir da base, com a linha cortada na guarda (KVPREFIXO).

        @param total tokens do prompt.
        @param base 0 ou a guarda do prefixo reaproveitado (múltiplo de 2048, no máximo a guarda do prompt).
        @return list[int] tamanho de cada comando (1 = `passo`), na ordem, a partir da base.
        @throws ValueError base fora do contrato (plano_prefill_reaproveitado).
        @llmdoc Com `prefill_prefixo_reaproveitado=sessao` o HOST corta a linha que cruzaria a guarda em toda
                requisição, inclusive na de base 0, então o plano tem de ser este mesmo sem reaproveitar. Capacidade
                da linha: o pedaço do M8B ou o bloco externo de 2048.
        """
        capacidade = self.pedaco if self.bloco_unico else BLOCO_EXTERNO
        return [n for _posicao, n in plano_prefill_reaproveitado(total, base, capacidade)]

    def _obter_preaquecimento(self) -> PreaquecimentoEngram:
        """Pré-aquecimento Engram do motor (mapa da tabela e vistas dos shards), aberto uma vez.

        @return PreaquecimentoEngram
        @throws ValueError mapa do checkpoint fora do contrato da `TabelaPLE`; OSError abertura das vistas recusada.
        @llmdoc Criação tardia, na primeira requisição que precisa (E16): falha aqui é erro de configuração e sobe para
                essa requisição. Só chamado com `preaquecer_engram` ligado. No lote, várias threads HTTP podem chegar
                juntas: a criação fica sob uma trava própria (não a do estado, para `state()` não esperar a leitura
                dos cabeçalhos), e as vistas são compartilhadas por todas as vagas.
        """
        with self._trava_preaquecimento:
            if self._preaquecimento_engram is None:
                self._preaquecimento_engram = PreaquecimentoEngram(self.pasta_pesos)
            return self._preaquecimento_engram

    def _fechar_preaquecimento(self) -> None:
        """Fecha as vistas do pré-aquecimento Engram, se abertas.

        @return None
        @llmdoc Chamado por `shut_down`, sem requisição em curso. A próxima requisição atendida reabre as vistas; com
                a SondaFilaGPU fechada pelo `shut_down()`, não há próxima requisição atendida (a troca nova é
                recusada com "sonda da fila fechada").
        """
        with self._trava_preaquecimento:
            preaquecimento, self._preaquecimento_engram = self._preaquecimento_engram, None
        if preaquecimento is not None:
            preaquecimento.fechar()

    def _iniciar_preaquecimento(self, c: _Conducao) -> None:
        """Começa o pré-aquecimento das próximas linhas de prefill de uma requisição de uma vaga, se ligado.

        @param c condução com plano e base correspondentes ao sufixo a enviar.
        @return None
        @throws ValueError plano ou checkpoint inválido; OSError abertura das vistas recusada.
        @llmdoc Não abre o mapa em pedidos só com passos M1. As vistas são reaproveitadas entre requisições.
        """
        if not self.preaquecer_engram or not any(tamanho > 1 for tamanho in c.plano):
            return
        c.preaquecimento = self._obter_preaquecimento().iniciar(c.ids, c.plano, base=c.base)

    @staticmethod
    def _encerrar_preaquecimento(c: _Conducao) -> dict | None:
        """Junta a thread de pré-aquecimento de uma requisição de uma vaga, se houver, e devolve o recibo.

        @param c condução da requisição corrente.
        @return dict | None recibo, ou None se não houve pré-aquecimento ativo.
        @llmdoc A condução esquece a thread depois da primeira chamada. O `finally` de `generate` cobre saídas antes do
                decode.
        """
        if c.preaquecimento is None:
            return None
        recibo = c.preaquecimento.encerrar()
        c.preaquecimento = None
        return recibo

    def _conduzir(self, prompt: _PromptPreparado, c: _Conducao) -> Iterator[dict]:
        """Corpo de uma requisição: troca, prefill, decode, `fim` e métricas.

        @param prompt prompt já preparado e conferido por `_preparar_prompt`.
        @param c condução compartilhada com o caminho de interrupção.
        @return Iterator[dict] eventos do contrato com o texto cru do modelo (sem o `error`, que `generate` emite, e sem
                `thinking` e `tool_call`, que são do envoltório `parse_events`).
        @throws RecusaMotor primeira linha recusada pelo motor (depois do `start`); ErroResidente falha do residente
                ou do motor.
        @llmdoc Métricas no relógio do servidor (PLANO §2.6): TTFT e prefill do primeiro bloco ao primeiro token,
                com o preparo da troca fora (vai em `motor_real.preparo_ms` e `ttft_com_preparo_ms`); decode do
                primeiro ao último token; aceitação do MTP pelo stderr (`mtp verificado`) e, sem essas linhas, pelo
                protocolo; espera do Engram pela fase `Engram_espera_linhas_auxiliar` do `perfil_HOST_E3`. A duração
                e o TTFT com preparo contam desde `c.inicio`, antes da tokenização. Na sessão aberta o cabeçalho
                `requisicao <total>` sai depois da prontidão e antes do primeiro bloco (fora do TTFT); a troca não
                fecha no fim e `real_engine.requests_in_switch` conta os `fim` dela. Com o reaproveitamento do
                prefixo (JUNCAO-KV-SESSAO), a base sai do CachePrefixoSessao, vai no cabeçalho com o fnv dos ids até
                ela, o prompt segue a partir dela pelo plano cortado na guarda, `prefill_tok_s` conta só os tokens
                calculados (total − base) e `reused_tokens` vai no `start` (previsto) e no `real_engine` do
                `end` (efetivo); diferem só se a troca foi renovada no meio. E16 (`preaquecer_engram`): com troca nova,
                o pré-aquecimento começa antes do preparo (base 0); com a sessão viva, depois da base decidida; é
                encerrado no primeiro token, e o recibo vai em `real_engine.engram_prewarm` do `end`.
                `current_request` leva `consumed` (tokens do prompt já enviados, a partir da base) e `base`, que o
                amostrador da vazão ao vivo do painel (`llm_http_server.metrics.live_throughput`) lê a cada segundo.
        """
        inicio = c.inicio
        tokenizador = self._obter_tokenizador()
        self._atualizar(state="reading", context_used=0, current_request=None, detalhe={"last_error": None})
        c.ids, c.plano = prompt.ids, prompt.plano
        total, maximo, paradas = len(c.ids), prompt.maximo, prompt.paradas
        # KVPREFIXO: base prevista pelo prefixo guardado na troca aberta; uma troca nova (motor saiu) zera o cache.
        sessao_viva = self._sessao is not None and not self._sessao.motor_saiu()
        base_prevista = self._cache_prefixo.consultar(c.ids, 0) if self.reaproveitar_prefixo and sessao_viva else 0
        self._atualizar(requisicao={"id": c.id, "tokens": total, "progress": 0.0, "consumed": 0, "base": 0})
        yield {"type": "start", "id": c.id, "prompt_tokens": total, "reused_tokens": base_prevista}
        yield {"type": "phase", "phase": "reading", "progress": 0.0}

        if not sessao_viva:
            # E16: troca nova não tem KV guardado; sobrepõe o início da leitura à prontidão nativa.
            self._iniciar_preaquecimento(c)
        inicio_preparo = time.perf_counter()
        if not sessao_viva or self.modo == "session_per_request":
            # Troca nova (inclusive a sessão cujo motor saiu, que `_sessao_para` reabre): o preparo é `fila`, não
            # prefill, para o painel e para a vazão ao vivo.
            self._atualizar(state="queued")
        c.sessao = self._sessao_para(total, maximo)
        if self.mtp:
            for _ in c.sessao.aguardar_pronto(self.prontidao_segundos):
                yield {"type": "phase", "phase": "reading", "progress": 0.0}
        preparo_ms = (time.perf_counter() - inicio_preparo) * 1000
        self._atualizar(state="reading", detalhe={"session": "ready"})
        desde_stderr = c.sessao.tamanho_stderr()
        if self.modo == "open_session" and self.reaproveitar_prefixo:
            # A base efetiva só cai abaixo da prevista se a troca foi renovada no meio (cache esquecido).
            c.base = self._cache_prefixo.consultar(c.ids, 0)
            c.guarda = total // BLOCO_EXTERNO * BLOCO_EXTERNO
            if not c.base:
                # O HOST descarta o prefixo guardado ao aceitar a primeira linha de uma requisição de base 0.
                self._cache_prefixo.invalidar("base_zero")
            c.plano = self._plano_reaproveitado(total, c.base)
            c.consumidos = c.base
            if sessao_viva:
                self._iniciar_preaquecimento(c)
            c.sessao.abrir_requisicao(total, c.base, self._cache_prefixo.fnv_prefixo(c.base) if c.base else None)
            if c.base:
                self._cache_prefixo.contar_reaproveitamento(c.base)
        elif self.modo == "open_session":
            if sessao_viva:
                self._iniciar_preaquecimento(c)
            c.sessao.abrir_requisicao(total)
        self._atualizar(requisicao={"consumed": c.consumidos, "base": c.base})

        inicio_prefill = time.perf_counter()
        saida = None
        while c.indice_plano < len(c.plano):
            saida = self._enviar_proximo_prefill(c)
            progresso = c.consumidos / total
            self._atualizar(context_used=c.consumidos, requisicao={"progress": progresso,
                                                                     "consumed": c.consumidos})
            yield {"type": "phase", "phase": "reading", "progress": progresso}
        primeiro_token = time.perf_counter()
        recibo_preaquecimento = self._encerrar_preaquecimento(c)

        self._atualizar(state="generating", requisicao={"output_tokens": 0, "progress": 0.0})
        yield {"type": "phase", "phase": "generating"}
        montador = MontadorTexto(tokenizador, paradas)
        posicao, emitidos, motivo = total, 0, None
        aceitos_protocolo = propostos_protocolo = 0

        def consumir(token: int):
            """Processa um token gerado e diz o motivo de parar, se houver.

            @param token ID gerado.
            @return tuple (delta de texto, motivo ou None).
            @llmdoc EOS encerra sem texto; parada encerra com o texto até antes dela.
            """
            nonlocal emitidos
            emitidos += 1
            if token in tokenizador.eos:
                return montador.concluir(), "end_turn"
            delta, parou = montador.adicionar(token)
            if parou:
                return delta, "stop_sequence"
            if emitidos >= maximo:
                return delta + montador.concluir(), "max_tokens"
            return delta, None

        delta, motivo = consumir(saida)
        self._atualizar(requisicao={"output_tokens": emitidos, "progress": emitidos / maximo})
        if delta:
            yield {"type": "text", "delta": delta}
        while motivo is None:
            if self.mtp:
                limite = min(LIMITE_MTP, maximo - emitidos)
                tokens = c.sessao.mtp(saida, posicao, limite)
                aceitos_protocolo += len(tokens) - 1
                propostos_protocolo += min(DRAFTS_MTP, limite - 1)
            else:
                tokens = [c.sessao.argmax("passo %d %d" % (saida, posicao))]
            posicao += len(tokens)
            for token in tokens:
                delta, motivo = consumir(token)
                self._atualizar(context_used=posicao,
                                requisicao={"output_tokens": emitidos, "progress": emitidos / maximo})
                if delta:
                    yield {"type": "text", "delta": delta}
                if motivo is not None:
                    break
            saida = tokens[-1]
        fim_decode = time.perf_counter()

        c.fim_enviado = True
        c.sessao.fim_requisicao()
        texto_stderr = c.sessao.ler_stderr(desde_stderr)
        final_troca = None
        if self.modo == "session_per_request":
            final_troca = c.sessao.encerrar(self.prazo_fim_troca_s)
            texto_stderr = c.sessao.ler_stderr(desde_stderr)
            self._atualizar(detalhe={"session": "absent", "contaminated": final_troca.get("contaminado")})
        elif self.modo == "open_session":
            self._atualizar(detalhe={"requests_in_switch": c.sessao.requisicoes})
        c.concluida = True
        c.sessao = None
        tokens_saida = len(montador.ids)
        metricas_stderr = extrair_metricas_stderr(texto_stderr)
        prefill_s = primeiro_token - inicio_prefill
        decode_s = fim_decode - primeiro_token
        passos_decode = emitidos - 1
        verificacoes = metricas_stderr["mtp_verificacoes"]
        propostos_stderr = metricas_stderr["mtp_drafts_propostos"]
        if verificacoes and propostos_stderr:
            aceitacao, fonte_aceitacao = metricas_stderr["mtp_drafts_aceitos"] / propostos_stderr, "stderr"
        elif propostos_protocolo:
            aceitacao, fonte_aceitacao = aceitos_protocolo / propostos_protocolo, "protocolo"
        else:
            aceitacao, fonte_aceitacao = None, None
        metricas = {
            "prefill_tok_s": (total - c.base) / prefill_s if prefill_s > 0 else None,
            "decode_tok_s": passos_decode / decode_s if passos_decode > 0 and decode_s > 0 else None,
            "ttft_ms": prefill_s * 1000,
            "time_per_token_ms": decode_s * 1000 / passos_decode if passos_decode > 0 else None,
            "mtp_acceptance": aceitacao,
            "engram_misses": metricas_stderr["engram_faltas"],
            "engram_wait_ms": metricas_stderr["engram_espera_ms"],
            "duration_ms": (time.perf_counter() - inicio) * 1000,
        }
        self._atualizar(state="idle", context_used=0, current_request=None)
        yield {"type": "end", "reason": motivo, "output_tokens": tokens_saida, "metrics": metricas,
               "real_engine": {"mode": self.modo, "switch": self._detalhe["switch"], "setup_ms": preparo_ms,
                              "ttft_with_setup_ms": (primeiro_token - inicio) * 1000,
                              "tokens_emitidos_motor": emitidos, "mtp_verificacoes": verificacoes,
                              "fonte_mtp_aceitacao": fonte_aceitacao, "final_troca": final_troca,
                              "reused_tokens": c.base,
                              **({"engram_prewarm": recibo_preaquecimento} if self.preaquecer_engram else {})}}

    def _enviar_proximo_prefill(self, c: _Conducao) -> int:
        """Envia o próximo comando do plano de prefill.

        @param c condução.
        @return int argmax devolvido.
        @throws ErroResidente resposta fora do protocolo; RecusaMotor linha recusada pelo motor.
        @llmdoc `bloco <posicao> <ids...>` para M > 1, `passo <id> <posicao>` para M1. KVPREFIXO: a resposta à linha
                do prompt que termina na guarda (acima da base) quer dizer que o HOST guardou o prefixo [0, G) (a
                falha da guarda derruba a troca, não responde); o cache anota esses ids. E16: antes de cada `bloco`,
                libera o pré-aquecimento do pedaço seguinte (só atualiza o limite da thread; nunca bloqueia).
        """
        m = c.plano[c.indice_plano]
        trecho = c.ids[c.consumidos:c.consumidos + m]
        if m == 1:
            saida = c.sessao.argmax("passo %d %d" % (trecho[0], c.consumidos))
        else:
            if c.preaquecimento is not None:
                c.preaquecimento.liberar_para_envio(c.indice_plano)
            saida = c.sessao.argmax("bloco %d %s" % (c.consumidos, " ".join("%d" % t for t in trecho)))
        c.consumidos += m
        c.indice_plano += 1
        if m > 1 and c.guarda > c.base and c.consumidos == c.guarda:
            self._cache_prefixo.registrar(c.ids, c.guarda)
        return saida

    def _concluir_apos_interrupcao(self, c: _Conducao, falha: BaseException | None = None) -> None:
        """Leva o motor de volta a um ponto válido do protocolo depois de cancelamento ou falha.

        @param c condução da requisição interrompida.
        @param falha exceção que interrompeu a condução, ou None quando o consumidor desistiu (GeneratorExit).
        @return None
        @llmdoc Com a troca aberta e o `fim` ainda não enviado: espera a prontidão, envia o restante do prompt e o
                `fim`; na troca por requisição, encerra a troca. Troca recusada pelo motor (`sessao.recusa`): não
                envia nada, encerra a troca pelo EOF nos dois modos e confere o recibo limpo. Se isso falhar, fecha
                pipes e canal, registra a contaminação comunicada pelo residente no recibo final e põe o motor em
                `erro`. Nunca mata nem encerra o residente. Sessão aberta: recusa por requisição (RecusaMotor
                por_requisicao) não envia nada e mantém a troca; sem requisição aberta (falha antes do cabeçalho ou
                cabeçalho não aceito) também não envia nada; com requisição aberta conclui prompt e `fim` como a
                contínua. Depois de uma falha que não é recusa por requisição, a troca aberta é encerrada pelo EOF
                entre requisições (estado limpo para o residente) em vez de seguir com um estado que não foi
                conferido; a desistência do consumidor mantém a troca. Toda falha (recusa inclusive) esquece o prefixo
                guardado do cache; a desistência o mantém, porque o resto do prompt e o `fim` seguem o plano (e a
                linha que termina na guarda ainda registra o prefixo, se não tinha saído).
        """
        sessao = c.sessao
        if sessao is None or c.concluida:
            return
        if falha is not None:
            # KVPREFIXO: depois de falha ou recusa o servidor não sabe mais o que o HOST guardou; esquecer é seguro
            # (a próxima requisição recalcula desde 0), lembrar errado daria um cabeçalho recusado.
            self._cache_prefixo.invalidar("refusal" if isinstance(falha, RecusaMotor) else "interruption")
        try:
            if sessao.recusa is not None:
                if sessao is self._sessao:
                    self._sessao = None
                final = sessao.encerrar(self.prazo_fim_troca_s)
                self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
                return
            if self.modo == "open_session" and isinstance(falha, RecusaMotor) and falha.por_requisicao:
                return
            if not c.fim_enviado and not sessao.motor_saiu() and sessao.em_requisicao:
                if self.mtp:
                    sessao.esperar_pronto(self.prontidao_segundos)
                while c.indice_plano < len(c.plano):
                    self._enviar_proximo_prefill(c)
                c.fim_enviado = True
                sessao.fim_requisicao()
            if self.modo == "session_per_request" or (self.modo == "open_session" and falha is not None):
                if sessao is self._sessao:
                    self._sessao = None
                final = sessao.encerrar(self.prazo_fim_troca_s)
                self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
        except Exception as erro:
            sessao.fechar()
            if sessao is self._sessao:
                self._sessao = None
            detalhe = {"session": "absent"}
            if sessao.final is not None and type(sessao.final.get("contaminado")) is bool:
                detalhe["contaminated"] = sessao.final["contaminado"]
            self._atualizar(detalhe=detalhe)
            self._marcar_erro("protocol not completed after interruption: %s: %s" % (type(erro).__name__, erro))
        finally:
            c.sessao = None

    def _liberar_sessao(self) -> dict | None:
        """Encerra a troca da sessão contínua, se houver (chamado com a trava de geração tomada).

        @return dict resposta final ou None.
        @throws ErroResidente troca terminou fora do contrato.
        @llmdoc Atualiza o detalhe com a contaminação informada pelo residente. O prefixo guardado morre com a troca.
        """
        self._cache_prefixo.invalidar("exchange_end")
        limpar_cache_imagens()
        sessao, self._sessao = self._sessao, None
        if sessao is None:
            return None
        try:
            final = sessao.encerrar(self.prazo_fim_troca_s)
        except Exception as erro:
            self._marcar_erro("session release: %s: %s" % (type(erro).__name__, erro))
            self._atualizar(detalhe={"session": "absent"})
            raise
        self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
        return final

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
        if self._sessao is None and self._sessao_lote is None and not self._trava_gpu.tomada:
            return
        self._temporizador = threading.Timer(self.liberar_apos_ocioso_s, self._liberar_se_ocioso)
        self._temporizador.daemon = True
        self._temporizador.start()

    def _liberar_se_ocioso(self) -> None:
        """Libera troca e trava da GPU se nenhuma requisição estiver em curso.

        @return None
        @llmdoc Trava não bloqueante: requisição em curso reagenda ao terminar. Falha da liberação não sobe (não há
                quem a receba numa thread de temporizador): `_liberar_sessao` já a registrou em `state()`, e a
                trava da GPU continua tomada porque o estado da GPU é desconhecido. No lote, só libera sem requisição
                nem vaga ocupada: a última requisição a sair reagenda; a vaga de uma sequência cancelada, que o
                condutor ainda conclui sem requisição nenhuma, reagenda aqui mesmo.
        """
        if self.modo == "batch":
            with self._trava_lote:
                if self._ativas_lote:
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
            return
        if not self._trava_geracao.acquire(blocking=False):
            return
        try:
            self._temporizador = None
            self._liberar_sessao()
            self._soltar_trava()
        except ErroResidente:
            return
        finally:
            self._trava_geracao.release()

    # ------------------------------------------------------------------ cessão à fila da GPU (E17)

    def _consultar_sonda(self) -> str | None:
        """Pergunta à sonda da fila se a bancada precisa da GPU.

        @return str|None motivo da cessão (inclusive a falha da sonda repetida, que conta como pedido) ou None.
        @llmdoc Uma falha da sonda que não passou pela política de retentativa (ErroSonda simples: Linux direto,
                código 2, saída fora do contrato, `erro_sonda` do ajudante persistente ou sonda com uma tentativa
                só) é relida uma vez, na hora e sem espera: se a releitura responde, vale a resposta dela (motivo
                ou None), porque a falha isolada de uma chamada não diz que a fila pede a GPU. A falha que já
                esgotou as retentativas do transporte (ErroSondaAposRetentativas) não é relida de novo, nem a sonda
                fechada pelo `shut_down()` (ErroSondaFechada), que não volta a responder. Falha também na releitura,
                ou depois das retentativas, não é silenciosa: vira motivo explícito com os erros, fica em
                `motor_real.cessao` e faz a sessão ceder (ou recusa a troca nova), porque fechar a sessão nunca muda
                bits e só custa o preparo da próxima troca, enquanto segurar a GPU com a fila pedindo derruba a
                rodada dela (HTTP_NAO_OCIOSO). O prazo de cada chamada continua o da SondaFilaGPU; com as duas
                vencendo, a decisão sai depois dos dois prazos. Exceção que não é ErroSonda sobe: no vigia ela vira
                cessão por `_tique_vigia`.
        """
        try:
            return self._sonda_fila()
        except ErroSondaAposRetentativas as esgotada:
            return "queue probe failed after retries (%s)" % (esgotada,)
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
                liberação já fica registrada em `state()` por `_liberar_sessao`.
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
        """Fecha a sessão ociosa e solta a trava quando a fila da GPU pede a bancada ou o motor saiu sozinho.

        @param motivo_imposto motivo já decidido por quem chama (falha do vigia em `_tique_vigia`); com ele a sonda
               não é consultada. None = consulta normal.
        @return str|None motivo da cessão feita, ou None quando nada mudou.
        @llmdoc Sem troca nem trava não consulta nada. A sonda roda fora da trava de geração para não bloquear
                requisições durante a consulta; só a liberação toma a trava,
                sem bloquear: requisição em curso adia a cessão para o próximo tique. Motor que saiu entre requisições
                (residente perdeu a troca) é liberado também, para o erro aparecer em `state()` sem esperar a próxima
                requisição. A cessão esquece o prefixo guardado (a troca morre) e publica `motor_real.cessao`. No
                lote vai por `_ceder_lote_se_preciso`, que só cede com todas as vagas livres.
        """
        if self.modo == "batch":
            return self._ceder_lote_se_preciso(motivo_imposto)
        sessao = self._sessao
        if sessao is None and not self._trava_gpu.tomada:
            return None
        motivo = motivo_imposto
        if motivo is None and sessao is not None and sessao.motor_saiu():
            motivo = "engine exited between requests"
        if motivo is None:
            motivo = self._consultar_sonda()
        if motivo is None or not self._trava_geracao.acquire(blocking=False):
            return None
        try:
            self._cancelar_temporizador()
            self._liberar_sessao()
            self._soltar_trava()
            self._atualizar(detalhe={"yield": {"reason": motivo, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}})
            return motivo
        except ErroResidente:
            return None
        finally:
            self._trava_geracao.release()

    def _ceder_lote_se_preciso(self, motivo_imposto: str | None = None) -> str | None:
        """Cessão do lote: fecha a troca em lote e solta a trava quando a fila pede e nenhuma vaga está ocupada.

        @param motivo_imposto motivo já decidido por quem chama (falha do vigia); com ele a sonda não é consultada.
        @return str|None motivo da cessão feita, ou None quando nada mudou.
        @llmdoc Mesma regra da sessão aberta com a vaga no lugar da requisição: com requisição em curso, abertura da
                troca em andamento ou vaga ocupada (`CondutorLote.ocupadas()`, que conta também a vaga que ainda
                conclui o protocolo), a cessão espera o próximo tique. A sonda roda fora da trava do lote.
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
            if (self._ativas_lote or self._abertura_lote is not None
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

    # ------------------------------------------------------------------ lote (vagas 2 e 4, e 1 com o perfil "1")

    def _iniciar_perfil_lote(self, perfis: dict | None) -> None:
        """Confere o perfil de lote escolhido e monta o argv da troca em lote.

        @param perfis `perfis_vagas` já conferido na forma, ou None quando ausente.
        @return None
        @throws ValueError perfil ausente, argv do manifesto recusado por `opcoes_argv_serve`, rota sem 2048 e MTP,
                sessão aberta ou prefixo de sessão no argv do lote, argv da troca recusado por `argv_troca_lote`, ou
                manifesto sem `contexto=` ou com ele fora de CONTEXTOS_PERFIL_LOTE; OSError DLL de lote (`motor_dll`)
                ausente ou manifesto ilegível.
        @llmdoc O argv da troca é `argv_troca_lote(argv_de_manifesto(manifesto do perfil), N, lote_programas,
                lote_rota, lote_pedaco_M8B, lote_prefixo_reaproveitado)`: o mesmo das janelas físicas de bits, não o
                argv de uma vaga com caminhos trocados. O `contexto_max` (T por vaga, admissão e estado) é o
                `contexto=` desse argv, o mesmo com que o motor da troca roda: fonte única, sem comparação com o
                `contexto` do perfil, que não é lido. O prefixo da sessão aberta (`prefill_prefixo_reaproveitado`)
                continua recusado no manifesto do perfil; o do lote vem só da chave `lote_prefixo_reaproveitado` do
                perfil, que liga `reaproveitar_prefixo` (prefixo por vaga). No perfil "1" sem `lote_programas`, o argv
                sai sem `lote_programas=` (o HOST roda a vaga única pelo B1 alias, sem programa justaposto).
        """
        if perfis is None or str(self.capacidade) not in perfis:
            raise ValueError("vagas=%d requires the profile \"%d\" in perfis_vagas" % (self.capacidade, self.capacidade))
        perfil = perfis[str(self.capacidade)]
        if not Path(perfil["motor_dll"]).is_file():
            raise OSError("motor_dll of profile \"%d\" missing: %s" % (self.capacidade, perfil["motor_dll"]))
        base = argv_de_manifesto(perfil["manifesto_referencia"])
        opcoes = opcoes_argv_serve(base)
        motor_nativo = perfil.get("motor_nativo")
        self._motor_nativo = motor_nativo
        if motor_nativo == "mistral5":
            prefixo = perfil.get(OPCAO_PREFIXO_LOTE)
            self.argv_lote = argv_troca_lote(base, self.capacidade, None, perfil["lote_rota"],
                                             None, prefixo, kv_cache=perfil.get("kv_cache"))
            self.pedaco_lote = int(perfil.get("lote_pedaco_M8B", 4096))
        else:
            if opcoes.get("prefill_grande") != str(BLOCO_EXTERNO):
                raise ValueError("batch profile manifest requires prefill_grande=2048")
            if "prefill_sessao" in opcoes or "prefill_prefixo_reaproveitado" in opcoes:
                raise ValueError("the batch has no open session nor prefix reuse: remove prefill_sessao and "
                                 "prefill_prefixo_reaproveitado from the profile manifest")
            prefixo = perfil.get(OPCAO_PREFIXO_LOTE)
            self.argv_lote = argv_troca_lote(base, self.capacidade, perfil.get("lote_programas"), perfil["lote_rota"],
                                             perfil["lote_pedaco_M8B"], prefixo,
                                             dflash2_pesos=perfil.get("dflash2_pesos"),
                                             dflash2_al_min=perfil.get("dflash2_al_min"),
                                             lote_radix_slots=perfil.get("lote_radix_slots"),
                                             lote_quente_linhas=perfil.get("lote_quente_linhas"),
                                             lote_kv_paginas=perfil.get("lote_kv_paginas"),
                                             kv_cache=perfil.get("kv_cache"),
                                             yarn_fator=perfil.get("yarn_fator"))
            self.pedaco_lote = pedaco_M8B(opcoes_argv(self.argv_lote))
        self.imagem_linhas_max = linhas_imagem_max(self.argv_lote)
        self.politica_lote_npu = validar_politica_lote_npu(
            opcoes_argv(self.argv_lote).get("prefill_NPU_politica_lote", POLITICA_LOTE_NPU_PADRAO))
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
        self.modo = "batch"
        self.reaproveitar_prefixo = prefixo == PREFIXO_POR_VAGA

    def _estado_lote(self) -> dict:
        """Estado do motor em lote, pela telemetria do condutor.

        @return dict do contrato com `slots`, `max_context` por vaga, `sequences` (as vagas ocupadas), `batch`,
                `real_engine` e `prefix_cache`: indisponível (MOTIVO_SEM_CACHE_PREFIXO_LOTE) sem o prefixo por vaga;
                com ele, disponível, com `saved_position` (a maior entre as vagas), `positions_per_slot` e os
                contadores das trocas encerradas somados aos do condutor vivo.
        @llmdoc Sem condutor (antes da primeira troca ou depois de liberar), as listas vêm vazias e as posições por
                vaga, zeradas. `queued` durante a abertura da troca e `error` depois de uma falha sem sequência em curso.
                O formato do `prefix_cache` com o prefixo por vaga é o do CachePrefixoSessao mais `positions_per_slot`,
                `radix_nodes` (nós vivos da ArvorePrefixoRadix do condutor; 0 sem condutor),
                `radix_cross_slot_reuses` (somado entre trocas), `mode` (`slot`) e `origin` (a chave do
                perfil que ligou o cache), lidos pelo cartão do painel.
        """
        condutor = self._condutor
        retrato = condutor.telemetria() if condutor is not None else {"sequences": [], "batch": None}
        estado = estado_de_lote(retrato, None, self.contexto_max, self.modelo)
        estado["model_name"] = self._modelo_ativo["name"]
        estado["active_model"] = dict(self._modelo_ativo)
        estado["gdn_mxfp4"] = self._modelo_ativo["gdn_mxfp4"]
        estado["gdn_mxfp4_mode"] = self._modelo_ativo["gdn_mxfp4_mode"]
        estado["slots"] = self.capacidade
        with self._trava_estado:
            if not retrato["sequences"]:
                if self._abertura_lote is not None:
                    estado["state"] = "queued"
                elif self._estado["state"] == "error":
                    estado["state"] = "error"
            estado["real_engine"] = dict(self._detalhe)
            acumulado = dict(self._prefixo_lote_acumulado)
        if not self.reaproveitar_prefixo:
            estado["prefix_cache"] = self._cache_prefixo.estado(False, MOTIVO_SEM_CACHE_PREFIXO_LOTE)
            return estado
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
                prefixos morre com a troca. Sem o prefixo por vaga não há o que somar.
        """
        if condutor is None or not self.reaproveitar_prefixo:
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

    def _gerar_lote(self, pedido: dict) -> Iterator[dict]:
        """Atende um pedido numa vaga do lote.

        @param pedido dict do contrato.
        @return Iterator[dict] inicio, fase lendo (com sinais durante a abertura da troca), fase gerando, raciocinio,
                texto, chamada e fim; ou erro como último.
        @throws Nenhuma: falhas viram evento `error`.
        @llmdoc Ferramentas (E21): os eventos da vaga passam por `parse_events` com o `preparo` desta requisição
                (interpretador, chamadas e diagnóstico novos a cada pedido, nada compartilhado entre vagas); o `end`
                que sai do envoltório (motivo `tool_call`, `tool_diagnostics`) é o que recebe as métricas do
                stderr e o `real_engine`. A chamada forçada já desligou o raciocínio no `_preparar_prompt`
                (`variaveis_da_geracao`), então o envoltório nunca recusa a combinação prefixo com `<think>` aberto.
                Mesmas recusas antes do `start` de uma vaga (`_preparar_prompt`, com o contexto por vaga). Fechar o
                gerador no meio pede ao condutor o encerramento da vaga, que conclui o protocolo dela em segundo
                plano. A recusa limpa da vaga (`recusado_seq` ou `recusado`) sai como `RecusaMotor` (400
                `engine_refusal`) só desta requisição, e a troca segue; a ErroSequenciaLote (pré-aquecimento da
                readmissão sem prefixo, ou recusa de uma linha `imagem` por defeito do servidor, como a seção que o
                residente não abre ou o CRC diferente) e a ErroPublicacaoImagens (seção de memória dos pixels) viram
                `erro` só desta requisição, também com a troca seguindo e sem pôr o motor em `erro`. Com imagem, os
                pixels são publicados depois da admissão, para a base que ela escolheu (`_publicar_imagens`, pela
                `conduzir_sequencia`), e a seção é do condutor desde a entrega até as linhas `imagem` saírem ou a vaga
                ser liberada, inclusive com o cliente fora. Falha fatal do condutor encerra a
                troca pelo caminho de falha e põe o motor em `erro`. A vaga é a primeira livre; com todas ocupadas, a fila do
                núcleo segura o pedido (ela admite no máximo `capacidade` gerações). Com o prefixo por vaga, a vaga e
                a base saem da admissão do condutor: o `start` leva a base prevista (`prever_base` no condutor vivo,
                0 sem condutor) e o `end` leva a efetiva em `real_engine.reused_tokens`. E16 (`preaquecer_engram`,
                só com linha `bloco` no plano): falha ao abrir o mapa ou as vistas é `error` antes do `start`, com o
                motor em `error`; sem condutor vivo o pré-aquecimento começa antes de `_garantir_lote` (base 0), senão na
                admissão (`_PreaquecimentoVaga`); é encerrado no primeiro token e no `finally`, e o recibo vai em
                `real_engine.engram_prewarm` do `end` (None sem pré-aquecimento). A conclusão crua não passa por
                `parse_events` e sai com o `TokenizadorCru`; com `cache_prompt` falso, a base prevista e a efetiva são 0.
        """
        try:
            prompt = self._prompt_do_pedido(pedido)
        except InvalidRequest as recusa:
            yield recusa.event()
            return
        except Exception as erro:
            yield {"type": "error", "message": texto_falha(erro)}
            return
        id_requisicao = str(pedido.get("id") or "req_real")
        preaquecimento = None
        with self._trava_lote:
            self._ativas_lote += 1
            self._cancelar_temporizador()
        if self.preaquecer_engram and any(tamanho > 1 for tamanho in prompt.plano):
            try:
                preaquecimento = _PreaquecimentoVaga(self._obter_preaquecimento(), prompt.ids, prompt.plano)
            except Exception as erro:
                with self._trava_lote:
                    self._ativas_lote -= 1
                self._agendar_liberacao()
                mensagem = "Engram prewarm: %s" % texto_falha(erro)
                self._marcar_erro(mensagem)
                yield {"type": "error", "message": mensagem}
                return
        inicio = time.perf_counter()
        condutor = sequencia = falha = None
        base_prevista = 0
        with self._trava_lote:
            vivo = self._condutor
        if self.reaproveitar_prefixo and prompt.usar_prefixo and vivo is not None and vivo.falha is None:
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
            desde_stderr = sessao.tamanho_stderr()
            publicar = (lambda base: self._publicar_imagens(prompt, base)) if prompt.imagens else None
            sequencia = condutor.admitir(id_requisicao, prompt.ids, prompt.plano, prompt.maximo,
                                         preaquecimento.admitir if preaquecimento is not None else None,
                                         chave=prompt.chave, publicar=publicar,
                                         temperatura=prompt.temperatura, top_p=prompt.top_p,
                                         top_k=prompt.top_k, seed=prompt.seed, ignorar_eos=prompt.ignorar_eos,
                                         # `logprobs: 0` pede só o token gerado, que o motor devolve junto do mais provável.
                                         logprobs=0 if prompt.logprobs is None else max(1, prompt.logprobs),
                                         usar_prefixo=prompt.usar_prefixo)
            fmt = self._formato_modelo()
            fim_rac = MISTRAL_THINKING_END if fmt == "mistral" else THINKING_END
            tokenizador = self._obter_tokenizador()
            eventos = conduzir_sequencia(condutor, sequencia, TokenizadorCru(tokenizador) if prompt.cru else tokenizador,
                                         prompt.paradas, anti_loop=prompt.anti_loop,
                                         thinking_budget=prompt.thinking_budget, raciocinio_aberto=prompt.raciocinio,
                                         fim_raciocinio=fim_rac, logprobs=prompt.logprobs)
            if not prompt.cru:
                eventos = parse_events(eventos, prompt.preparo, prompt.raciocinio, format_=fmt)
            for evento in eventos:
                if preaquecimento is not None and evento.get("type") == "phase" and evento.get("phase") == "generating":
                    preaquecimento.encerrar()
                if evento.get("type") == "end":
                    self._metricas_stderr_lote(evento, sessao.ler_stderr(desde_stderr), sequencia.vaga)
                    evento["real_engine"] = {"mode": self.modo, "switch": self._detalhe["switch"],
                                            "setup_ms": preparo_ms}
                    if self.reaproveitar_prefixo:
                        evento["real_engine"]["reused_tokens"] = sequencia.base
                    if self.preaquecer_engram:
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
        @llmdoc Com linhas `mtp verificado ... seq=<vaga>`, a aceitação passa a vir do stderr (mesma conta de uma
                vaga) e `lote.fonte_mtp_aceitacao` vira `stderr`; sem elas, fica a do protocolo. As faltas do Engram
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
                self._abertura_lote = {"pronta": threading.Event(), "erro": None}
                threading.Thread(target=self._abrir_lote, args=(self._abertura_lote,), name="mk395-abertura-lote",
                                 daemon=True).start()
            abertura = self._abertura_lote
        while not abertura["pronta"].wait(INTERVALO_SINAL_PREPARO_S):
            yield None
        if abertura["erro"] is not None:
            erro = abertura["erro"]
            if isinstance(erro, BancadaOcupada):
                raise BancadaOcupada(str(erro))
            raise ErroResidente("batch exchange opening failed: %s" % texto_falha(erro))

    def _abrir_lote(self, abertura: dict) -> None:
        """Abre a troca em lote com a DLL do perfil, espera a prontidão, confere `lote=<N>` e sobe o condutor.

        @param abertura {"pronta": Event, "erro": exceção ou None}, sinalizado no fim.
        @return None
        @llmdoc Prontidão sem `lote=<N>` (ou, com o prefixo por vaga, sem ` prefixo=vaga` no fim; sem ele, com o
                campo), ou linha `serve decode_mtp modo=lote` com outra capacidade: nenhuma linha
                sai; a troca é encerrada pelo EOF da entrada (sem comando consumido) e o recibo final é conferido. O
                condutor sobe com o prefixo por vaga quando o perfil o pede, com o pedaço do M8B como capacidade da
                linha do plano. O
                número de programas justapostos carregados vai ao detalhe (`programas_justapostos`, só telemetria;
                None sem a linha). Falha de abertura fecha pipes e canal e põe o motor em `erro` (salvo a bancada
                cedida à fila da GPU); a próxima requisição tenta de novo.
        """
        sessao = None
        try:
            sessao = self._nova_sessao(self.argv_lote, self.motor_dll_lote)
            sessao.esperar_pronto(self.prontidao_segundos)
            try:
                conferir_prontidao_lote(sessao.linha_pronto(), self.capacidade, self.reaproveitar_prefixo)
                kv_pool_vivo = ler_kv_pool_paginas(sessao.linha_pronto())
                lote_kv_pedido = None
                kv_fp8_pedido = False
                for arg in self.argv_lote:
                    if arg.startswith("lote_kv_paginas="):
                        try:
                            lote_kv_pedido = int(arg.partition("=")[2])
                        except ValueError:
                            lote_kv_pedido = None
                    elif arg == "kv_cache=fp8":
                        kv_fp8_pedido = True
                if lote_kv_pedido is not None and lote_kv_pedido > 0:
                    if kv_pool_vivo != lote_kv_pedido:
                        raise ErroProtocoloLote(
                            f"readiness line kv_pool_paginas={kv_pool_vivo!r} does not match requested "
                            f"lote_kv_paginas={lote_kv_pedido}"
                        )
                elif kv_fp8_pedido and getattr(self, "_motor_nativo", None) != "mistral5":
                    if kv_pool_vivo is None or kv_pool_vivo < 256:
                        raise ErroProtocoloLote(
                            f"kv_cache=fp8 requires readiness line kv_pool_paginas>=256 (got {kv_pool_vivo!r})"
                        )
                stderr_abertura = sessao.ler_stderr(0)
                programas = ler_programas_justapostos(stderr_abertura, self.capacidade)
                suporta_subbloco = ler_suporte_subbloco_prefill(stderr_abertura)
            except ErroProtocoloLote:
                final = sessao.encerrar(self.prazo_fim_troca_s)
                self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
                sessao = None
                raise
            condutor = CondutorLote(sessao.comando_bruto, self.capacidade, self._obter_tokenizador().eos,
                                    nome="mk395-condutor-lote-%s" % sessao.troca,
                                    prefixo_por_vaga=self.reaproveitar_prefixo, capacidade_linha=self.pedaco_lote,
                                    politica_lote_npu=self.politica_lote_npu,
                                    fatiar_prefill_com_decode=suporta_subbloco,
                                    radix_ativo=(getattr(self, "_motor_nativo", None) != "mistral5"),
                                    guarda_no_bloco=(getattr(self, "_motor_nativo", None) == "mistral5"))
            with self._trava_lote:
                self._sessao_lote, self._condutor = sessao, condutor
            self._atualizar(state="idle", detalhe={"session": "ready", "last_error": None,
                                                      "juxtaposed_programs": programas,
                                                      "kv_pool_paginas": kv_pool_vivo})
        except BaseException as erro:
            abertura["erro"] = erro
            if sessao is not None:
                sessao.fechar()
                detalhe = {"session": "absent"}
                if sessao.final is not None and type(sessao.final.get("contaminado")) is bool:
                    detalhe["contaminated"] = sessao.final["contaminado"]
                self._atualizar(detalhe=detalhe)
            if not isinstance(erro, BancadaOcupada):
                self._marcar_erro("batch exchange opening: %s" % texto_falha(erro))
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
        """Fecha a troca de um condutor em falha (chamado com a trava do lote).

        @param condutor condutor atual, já em falha.
        @return None
        @llmdoc Caminho de falha: fecha pipes e canal sem esperar o motor; o residente retém a troca e registra a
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
                condutor.parar(self.prazo_fim_troca_s)
            final = sessao.encerrar(self.prazo_fim_troca_s)
        except Exception as erro:
            self._marcar_erro("batch exchange release: %s: %s" % (type(erro).__name__, erro))
            self._atualizar(detalhe={"session": "absent"})
            raise ErroResidente("batch exchange release: %s: %s" % (type(erro).__name__, erro)) from erro
        self._atualizar(detalhe={"session": "absent", "contaminated": final.get("contaminado")})
        return final
