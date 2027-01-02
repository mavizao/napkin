"""Protocolo de linha multiplexado entre o servidor e o motor em lote justaposto (proposta LOTE-MUX v1).

Responsabilidades:
- Fixar, num ponto único, o texto das linhas que o servidor envia ao motor em lote e o das respostas que ele espera,
  para que o condutor (`condutor_lote.py`), o motor simulado em lote (`lote_simulado.py`) e o residente falso dos
  testes falem exatamente o mesmo protocolo.
- Montar o argv da troca em lote (`argv_troca_lote`) e conferir, na linha de prontidão do stderr, que o motor da troca
  é mesmo o motor em lote com a capacidade pedida (`conferir_prontidao_lote`), antes de qualquer linha: uma linha
  multiplexada enviada a um motor fora do lote (sem `serve_lote`) derruba a troca e contamina o residente. O lote de
  uma vaga (`serve_lote=1`, o perfil de uma vaga do modo `-fast`) fala o mesmo protocolo, com a vaga 0 só.
- Ler e conferir cada resposta (`ler_argmax`, `ler_argmax_logprobs`, `ler_entrada`, `ler_aceitos_lote`,
  `ler_aceitos_e_propostos_lote`, `ler_fim`), recusando com `ErroProtocoloLote` tudo que sair do contrato.

Contrato proposto à frente D15 (lote 2 justaposto, dona do protocolo do residente). `<s>` é a vaga da sequência no
lote, de 0 a N-1; cada vaga corresponde ao prefixo `lote<s>.` dos programas justapostos:

- Troca: argv de serve da rota 2048 com MTP, mais `serve_lote=<N>` e `lote_prefixo_reaproveitado=vaga`. A rota `NPU_entrada`
  é obrigatória. O HOST abre uma requisição da sessão E3 única por prompt
  de vaga, uma por vez. O pedaço do M8B
  pode vir do argv ou da configuração (`lote_pedaco_M8B`), na faixa que o HOST aceita (4096 a 32768). O motor escreve
  no stderr a linha de prontidão de hoje com `lote=<N>` acrescentado (`serve MTP pronto k=3 ... lote=<N>`). A troca
  vive enquanto houver uso; cada sequência entra e sai por linhas, sem trocar de motor.
- `entrar <s> <total> <maximo>` -> `entrou <s>`: abre a sequência na vaga livre `<s>` para um prompt de `<total>`
  tokens e até `<maximo>` tokens de saída (o motor dimensiona a partição do prefill por `<total>`). Recusa limpa: `recusado_seq <s> <motivo>`, sem nenhuma mudança de estado; a vaga continua
  livre e as outras sequências não são afetadas. A D15 recusa assim: `entrar` malformado, vaga ocupada, `<total>` ou
  `<maximo>` menor que 1, `<total> + <maximo>` acima do contexto da vaga (o `contexto=` do argv da troca: 131072 no
  perfil de 2 vagas, 65536 no de 4) e as conferências de admissão do HOST.
- `bloco <s> <posicao> <id0> ... <idM-1>` -> `argmax <s> <id|omitido>`: prefill da sequência `<s>`, no plano de
  `prefixo_kv.plano_prefill_reaproveitado(total, base, P)`: com `prefill_M8B=sim` a troca em lote exige `prefill_pedaco_M8B=<P>`
  no argv (arena fixa de P tokens; a D15 não tem os totais no argv para dimensioná-la) e o prefixo do prefill grande
  vai em linhas de até P tokens (`argmax <s> omitido` nos blocos intermediários sem `lm_head`); a cauda menor que 16 vai em `passo`. `recusado_seq` em `bloco` ou `passo` só vem de
  vaga livre, de erro de plano na PRIMEIRA linha do prompt ou, na rota NPU (`lote_rota=NPU_entrada`), da PRIMEIRA
  linha de um prompt com prefixo NPU enquanto outra vaga tem o prefixo NPU aberto (nos dois últimos casos a vaga volta
  a livre e exige `entrar` novo); da segunda linha em diante o erro é fatal.
- `passo <s> <id> <posicao>` -> `argmax <s> <id>`: passo M1 do prefill da sequência `<s>`, ou, com o prompt já
  consumido, um token de decode sem MTP (só usado nas sequências com log-probabilidades).
- `entrar ... logprobs=<k>` (1 a LOGPROBS_MAXIMO): toda resposta `argmax <s> <id>` da sequência termina em
  ` logprobs=<id>:<lp>,<id1>:<lp1>,...`, com o token devolvido e os `<k>` mais prováveis em ordem decrescente, sem
  temperatura nem cortes (`ler_argmax_logprobs`). O `mtp_lote` não devolve logits: a sequência gera por `passo`.
- `mtp_lote <s> <ancora> <posicao> <limite> [<s> <ancora> <posicao> <limite> ...]` ->
  `aceitos_lote <s> <n> <id0> ... <idn-1> [<s> <n> ...] [propostos=<p0>,<p1>,...]`: um passo de decode MTP para as
  sequências listadas (vagas distintas, todas com o prompt já consumido), num lançamento só. A resposta traz as
  sequências na mesma ordem do pedido, podendo anexar opcionalmente ` propostos=<p0>,<p1>,...` com o número exato de
  drafts propostos por vaga naquele passo (ex.: `7` em `T = 8` e `0` em cooldown `T = 1` no Glimmer). Cada entrada tem
  a semântica do `mtp <ancora> <posicao> <limite>` de lote 1 e TEM de dar os mesmos tokens que ele daria: é a regra de
  bits iguais por sequência.
- `fim <s>` -> `fim <s>`: encerra a sequência, zera o estado dela e libera a vaga. Só depois do prompt inteiro
  consumido nos motores v1 sem `fim_parcial=1` (a D15 responde `recusado_seq <s> fim antes de consumir o prompt`);
  motores que publicam `fim_parcial=1` na prontidão (como o Mistral 5 Nano) aceitam `fim <s>` durante a leitura para
  liberar imediatamente sequências canceladas.
- `recusado <motivo>`: linha sem vaga legível, vaga fora do lote, comando desconhecido ou `mtp_lote` recusado inteiro
  (vaga livre, repetida, fora do lote ou com prompt incompleto). Nada é executado e a troca segue, em qualquer linha.
  Fora das recusas, toda falha do motor continua fatal para a troca.
- Stderr: as linhas `mtp verificado`, `mtp adaptativo_t8` e `engram_leitura_linhas` de uma vaga terminam com ` seq=<s>`
  (fora do lote o sufixo é vazio); a recusa por vaga sai como `recusa_protocolo estado=sem_mudanca seq=<s>`.
- Resposta da D15 (26/11/2026 03:38) em `FRENTES-DECODE-20261126/D16-FILA-MULTI/RESPOSTA-D15.md`.

Prefixo reaproveitado por vaga (`lote_prefixo_reaproveitado=vaga`, em toda troca):
- A prontidão termina em `... cap=<c> kv_pool_paginas=<P> radix_lugares=<n> mtp_max=<M> lote=<N> prefixo=vaga` nos Qwen
  (`mtp_max` omitido em binários anteriores à Frente 5); o Mistral 5 e o Muse Glimmer 1.5 não têm árvore Radix e não
  declaram `radix_lugares`.
- `entrar <s> <total> <maximo>` continua com base 0: o prefixo guardado da vaga vale até o HOST aceitar a primeira
  linha do prompt dessa requisição, e então é descartado.
- `entrar <s> <total> <maximo> reaproveitar=<G> fnv=<16 hexadecimais minúsculos>`: G > 0, menor que `total`, igual a uma
  posição guardada (múltiplo de 2048 nos Qwen; no Mistral 5, também a guarda fina), e o fnv igual ao `fnv1a64_ids` dos G
  ids guardados; senão `recusado_seq <s> <motivo>` sem tocar estado. As linhas do prompt começam na posição G.
- O plano de linhas do prompt de toda requisição (base 0 ou G) é `plano_prefill_reaproveitado(total, base, P)` de
  `prefixo_kv.py`, com P o `prefill_pedaco_M8B` da troca; tamanho 1 é `passo`, os outros são `bloco`.
- Depois da resposta à linha `bloco` que termina exatamente na guarda G = `guarda_prefixo(total)`, com G acima da
  base, o HOST guarda o prefixo [0, G) da vaga antes de atender a linha seguinte. A linha que termina o prompt guarda o
  prefixo até `guarda_do_prompt(total, base)`, no meio dela, e publica na árvore também o de `fronteira_na_linha`. No
  Mistral 5 as guardas são as de `guardas_no_bloco(total)`, também no meio da linha. Recusa no `entrar` ou na primeira
  linha não muda o prefixo guardado; falha fatal mata a troca e todos os prefixos.

Imagem (contrato do residente da V3, `/tmp/visao/CONTRATO-RESIDENTE-PREFILL-V3.md`, e o lado HTTP em
`/tmp/visao/CONTRATO-HTTP-RESIDENTE.md`):
- A troca aceita imagem com `imagem_linhas_max=<N>` no argv (OPCAO_IMAGEM); sem a opção o servidor nunca manda imagem
  e recusa o pedido com 400 `vision_missing`; com mais de N tokens de imagem, 400 `media_exceeded`.
- `imagem <s> <inicio> <t> <h> <w> <hash> pixels <seção> <deslocamento> <bytes>` → `imagem <s> <linhas>`, entre o
  `entrou <s>` e a primeira linha do prompt, uma por imagem, em ordem de slot; grade do LLM (depois da fusão 2×2) e
  hash de 64 bits; os `pixel_values` BF16 ficam na seção de memória compartilhada do Windows. A imagem que termina
  inteira antes da base G confirmada pelo `entrou` vai como `imagem <s> <inicio> <t> <h> <w> <hash> prefixo`, sem
  dado: a torre não roda de novo para ela. `recusado_seq` numa
  linha `imagem` devolve a vaga a livre e vira 400 para a requisição; `recusado` numa linha `imagem` chega com a vaga
  aberta e é falha fatal do condutor. As linhas `bloco` continuam com os ids (o `<|image_pad|>`
  nas linhas de imagem, que o PLE e o Engram leem). O servidor não manda posições.
- O `fnv` do `reaproveitar` é o `prefixo_kv.fnv1a64_prefixo` (IDs, `FF FF FF FF`, d em int64 e as imagens antes de G).

Rota NPU (`lote_rota=NPU_entrada`, NPU-LOTE-B4): o prefixo NPU [base, G) de um prompt é uma requisição da sessão E3
única do HOST, aberta na primeira linha e concluída depois da linha que consome G. A primeira linha do prompt de uma vaga
enquanto outra tem o prefixo NPU aberto recebe `recusado_seq` (recusa limpa, a vaga volta a livre). O condutor nunca
manda isso: ele lê um prompt por vez, da sequência mais antiga em leitura, intercalado só com `mtp_lote`.

@package napkin.server.motor
@llmdoc Texto do protocolo LOTE-MUX v1: argv da troca, conferência da prontidão, montagem das linhas e leitura
        conferida das respostas. Sem estado e sem E/S; o transporte é de quem chama.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

OPCAO_LOTE = "serve_lote"
"""Opção do argv que liga o lote justaposto no motor (`serve_lote=<N>`)."""
ROTA_LOTE_NPU = "NPU_entrada"
"""Rota da troca em lote com a NPU no prefill de todas as vagas (NPU-LOTE-B4): a sessão E3 única do HOST, com a projeção
de entrada da GDN da camada 0 na NPU; as opções da rota NPU ficam no argv e são obrigatórias."""
ROTA_LOTE_GPU = "padrao"
"""Rota da troca em lote 100% GPU (`--no-npu` ou fallback automático BIOS/FCLK): exige `prefill_NPU=nao` sem abrir XRT/amdxdna."""
ROTAS_LOTE = (ROTA_LOTE_NPU, ROTA_LOTE_GPU)
"""Rotas aceitas na configuração do lote (`lote_rota`)."""
OPCOES_ROTA_NPU = ("prefill_NPU", "prefill_NPU_camadas", "prefill_NPU_diretorio")
"""Opções obrigatórias da rota NPU do prefill. Os valores são conferidos pelo HOST (`prefill_NPU=entrada` e lista CSV de camadas GDN em
`prefill_NPU_camadas`)."""
OPCOES_ROTA_NPU_OPCIONAIS = (
    "prefill_NPU_shared",
    "prefill_NPU_moe_lotes",
    "prefill_NPU_lookahead",
    "prefill_NPU_saida",
    "prefill_NPU_hc_baixo",
)
"""Opções opt-in/auto da rota NPU do prefill (`prefill_NPU_shared=auto|sim|nao`,
`prefill_NPU_moe_lotes=auto|eco|0..16[x256|x512]`,
`prefill_NPU_lookahead=auto|nao|sim|conservador|agressivo|equilibrado|maximo|cruzado|total`,
`prefill_NPU_saida=auto|nao|parcial|hibrido|misto|antecipado|total|adaptativo`,
`prefill_NPU_hc_baixo=auto|sim|nao`)."""
MAX_LOTES_MOE_NPU_HOST = 16
"""Teto `MAX_LOTES_MOE_NPU` de lotes agrupados `moe_G8_*` aceito pelo HOST (`f4_moe_grande/interface.h`)."""
PEDACO_M8B_MINIMO = 4096
"""Menor `prefill_pedaco_M8B` que o HOST aceita (`mk395_host.cpp`, leitura da opção: múltiplo de 2048 de 4096 a 32768)."""
PEDACO_M8B_MAXIMO = 32768
"""Maior `prefill_pedaco_M8B` que o HOST aceita."""
MARCA_PRONTO_LOTE = "serve MTP pronto k=3 "
"""Início da linha de prontidão do serve MTP; no motor em lote ela traz também `lote=<N>`."""
LIMITE_MTP_LOTE = 8
"""Maior `limite` padrão de uma entrada do `mtp_lote` (`1..8` tokens aceitos num único passo `T = 8` / DFlash2)."""
LIMITE_MTP_LOTE_T16 = 16
"""Maior `limite` estendido de uma entrada do `mtp_lote` para motores com `DFlash2 T = 16` (`Muse Glimmer 1.5`)."""
OPCAO_PREFIXO_LOTE = "lote_prefixo_reaproveitado"
"""Opção do argv com que o HOST guarda o prefixo por vaga (`lote_prefixo_reaproveitado=vaga`)."""
PREFIXO_POR_VAGA = "vaga"
"""Único valor aceito de OPCAO_PREFIXO_LOTE (no argv e na chave homônima do perfil de vagas)."""
MARCA_PRONTO_PREFIXO = "prefixo=vaga"
"""Último campo da linha de prontidão da troca."""


class ErroProtocoloLote(RuntimeError):
    """Resposta do motor em lote fora do contrato LOTE-MUX v1.

    @llmdoc Sempre fatal para a troca: quem conduz para de enviar linhas e encerra a troca pelo caminho de falha.
    """


class RecusaLinha(Exception):
    """O motor recusou a linha inteira sem executar nada (`recusado <motivo>`), e a troca segue.

    @llmdoc Só vem de linha que o servidor montou fora do contrato (vaga ilegível, comando desconhecido, `mtp_lote` com
            vaga inválida). Quem conduz decide pelo tipo da linha se a recusa é tolerável ou fatal.
    """

    def __init__(self, motivo: str) -> None:
        """Guarda o motivo.

        @param motivo texto depois de `recusado `.
        @return None
        @llmdoc A mensagem leva o motivo.
        """
        super().__init__("engine refused the line without executing anything: %s" % motivo)
        self.motivo = motivo


class RecusaSequencia(Exception):
    """O motor recusou limpo uma linha de uma vaga (`recusado_seq <s> <motivo>`).

    @llmdoc Não afeta a troca nem as outras sequências. No `entrar` e na primeira linha do prompt a vaga fica livre
            no motor e o pedido sai como 400 (`engine_refusal`) para o cliente dele (no motor real, como `RecusaMotor`
            da vaga); no `fim` e nas linhas seguintes do prompt o condutor trata como fatal.
    """

    def __init__(self, vaga: int, motivo: str) -> None:
        """Guarda a vaga e o motivo.

        @param vaga vaga recusada.
        @param motivo texto ASCII depois da vaga.
        @return None
        @llmdoc A mensagem leva o motivo para o cliente.
        """
        super().__init__("engine refused the line of slot %d without changing state: %s" % (vaga, motivo))
        self.vaga = vaga
        self.motivo = motivo


def argv_troca_lote(argv: list[str], capacidade: int, rota: str, pedaco: int | None = None, *,
                    dflash2_pesos: str | None = None,
                    lote_kv_paginas: int | None = None,
                    kv_cache: str | None = None,
                    yarn_fator: float | None = None,
                    kv_preguicoso: bool = False) -> list[str]:
    """Argv da troca em lote: o argv base com a rota NPU, mais o pedaço do M8B (se vier da configuração), `serve_lote=<N>` e `lote_prefixo_reaproveitado=vaga`.

    @param argv argv base de serve (lido por `opcoes_argv_serve`, sem comparação com a carga).
    @param capacidade número de vagas do lote (1 ou mais).
    @param rota `ROTA_LOTE_NPU`, a única rota aceita.
    @param pedaco `prefill_pedaco_M8B` vindo da configuração quando o argv base não o traz (o manifesto de produção
           de lote 1 não traz), ou None.
    @param dflash2_pesos pasta opcional do checkpoint DFlash2 (`dflash2_pesos=<dir>`).
    @param lote_kv_paginas quantidade opcional de páginas do pool compartilhado KV (`256..262143`).
    @param kv_cache formato opcional do KV cache da QSA (`"bf16"` padrão δ=0 ou `"fp8"` opt-in OCP FP8 E4M3FN).
    @return list[str] argv da troca: opções base mantidas, `prefill_pedaco_M8B=<P>` (se veio de `pedaco`),
            `serve_lote=<N>` e `lote_prefixo_reaproveitado=vaga`, nessa ordem.
    @throws ValueError capacidade menor que 1, opção do lote já presente, opção `prefill_NPU*` fora da lista conhecida,
            rota desconhecida, rota NPU sem uma das OPCOES_ROTA_NPU, pedaço no argv e na configuração ao mesmo tempo,
            `prefill_M8B=sim` sem pedaço ou pedaço fora do contrato do HOST.
    @llmdoc O tamanho de cada prompt vai na linha `entrar`, não no argv: a troca serve muitas sequências. Com o M8B, a
            D15 dimensiona a arena por `prefill_pedaco_M8B` (divergência 2 da RESPOSTA-D15). Na
            rota NPU (NPU-LOTE-B4) o HOST abre uma requisição da sessão E3 única por prompt de vaga, então o plano NPU
            não vem do argv; a decisão NPU ou GPU de cada linha é do próprio prompt e não depende da carga.
    """
    if not isinstance(capacidade, int) or isinstance(capacidade, bool) or capacidade < 1:
        raise ValueError("juxtaposed batch requires an integer capacity >= 1: %r" % (capacidade,))
    if rota not in ROTAS_LOTE:
        raise ValueError("unknown batch session route: %r (only %s)" % (rota, ", ".join(ROTAS_LOTE)))
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("batch session argv requires an executable and key=value options")
    opcoes = {}
    for argumento in argv[1:]:
        chave, separador, valor = argumento.partition("=")
        if not separador or not chave:
            raise ValueError("batch argument without key=value (positional HSACO is not accepted): %r" % argumento)
        if chave in (OPCAO_LOTE, OPCAO_PREFIXO_LOTE, "lote_kv_paginas", "kv_cache", "yarn_fator", "kv_preguicoso"):
            raise ValueError("base argv already has %s; the option comes from the batch configuration" % chave)
        if chave.startswith("prefill_NPU"):
            if chave not in OPCOES_ROTA_NPU and chave not in OPCOES_ROTA_NPU_OPCIONAIS:
                raise ValueError("NPU route option outside the known list: %s" % chave)
        opcoes[chave] = valor
    if rota == ROTA_LOTE_GPU:
        if opcoes.get("prefill_NPU") != "nao":
            raise ValueError("route %s requires prefill_NPU=nao in the base argv" % ROTA_LOTE_GPU)
        extras_npu = [k for k in opcoes if k.startswith("prefill_NPU_")]
        if extras_npu:
            raise ValueError("route %s forbids NPU options (%s)" % (ROTA_LOTE_GPU, ", ".join(sorted(extras_npu))))
    else:
        faltantes = [chave for chave in OPCOES_ROTA_NPU if not opcoes.get(chave)]
        if faltantes:
            raise ValueError("route %s requires %s in the base argv" % (ROTA_LOTE_NPU, ", ".join(faltantes)))
        if opcoes["prefill_NPU"] != "entrada":
            raise ValueError("route %s requires prefill_NPU=entrada" % ROTA_LOTE_NPU)
        _validar_opcoes_opcionais_npu(opcoes)
    extras = []
    if pedaco is not None:
        if "prefill_pedaco_M8B" in opcoes:
            raise ValueError("prefill_pedaco_M8B in the argv and in the batch configuration at the same time")
        if isinstance(pedaco, bool) or not isinstance(pedaco, int):
            raise ValueError("configured M8B chunk must be an integer: %r" % (pedaco,))
        opcoes["prefill_pedaco_M8B"] = str(pedaco)
        extras.append("prefill_pedaco_M8B=%d" % pedaco)
    if opcoes.get("prefill_M8B") == "sim":
        pedaco_M8B(opcoes)
    elif "prefill_pedaco_M8B" in opcoes:
        raise ValueError("prefill_pedaco_M8B requires prefill_M8B=sim (HOST rule)")
    extras.append("%s=%d" % (OPCAO_LOTE, capacidade))
    extras.append("%s=%s" % (OPCAO_PREFIXO_LOTE, PREFIXO_POR_VAGA))
    if dflash2_pesos is not None:
        if "dflash2_pesos" in opcoes:
            raise ValueError("dflash2_pesos in the argv and in the batch configuration at the same time")
        if not isinstance(dflash2_pesos, str) or not dflash2_pesos:
            raise ValueError("dflash2_pesos requires a non-empty folder: %r" % (dflash2_pesos,))
        extras.append("dflash2_pesos=%s" % dflash2_pesos)
    if lote_kv_paginas is not None:
        if (isinstance(lote_kv_paginas, bool) or not isinstance(lote_kv_paginas, int)
                or not 256 <= lote_kv_paginas <= 262143):
            raise ValueError("lote_kv_paginas must be an integer from 256 to 262143: %r" % (lote_kv_paginas,))
        extras.append("lote_kv_paginas=%d" % lote_kv_paginas)
    if kv_cache is not None:
        if kv_cache not in ("bf16", "fp8"):
            raise ValueError("kv_cache accepts only 'bf16' or 'fp8': %r" % (kv_cache,))
        extras.append("kv_cache=%s" % kv_cache)
    if kv_preguicoso:
        extras.append("kv_preguicoso=1")
    if yarn_fator is not None:
        if isinstance(yarn_fator, bool) or not isinstance(yarn_fator, (int, float)) or not (1.0 <= float(yarn_fator) <= 16.0):
            raise ValueError("yarn_fator must be between 1.0 and 16.0: %r" % (yarn_fator,))
        fator_f = float(yarn_fator)
        if fator_f > 1.0:
            extras.append("yarn_fator=%s" % repr(fator_f))
    return argv + extras


def _validar_opcoes_opcionais_npu(opcoes: dict[str, str]) -> None:
    """Confere no construtor do lote os valores de `OPCOES_ROTA_NPU_OPCIONAIS` contra o contrato do HOST.

    @param opcoes mapa `chave -> valor` extraído do `argv` na rota `ROTA_LOTE_NPU`
    @return None
    @throws ValueError valor fora do conjunto ou da faixa `0..16[x256|x512]` aceita por `mk395_host.cpp`
    """
    v_sh = opcoes.get("prefill_NPU_shared")
    if v_sh is not None and v_sh not in ("auto", "sim", "nao"):
        raise ValueError("prefill_NPU_shared accepts only auto, sim or nao: %r" % (v_sh,))
    v_lk = opcoes.get("prefill_NPU_lookahead")
    if v_lk is not None and v_lk not in (
        "auto", "nao", "sim", "conservador", "agressivo", "equilibrado", "maximo", "cruzado", "total"
    ):
        raise ValueError(
            "prefill_NPU_lookahead accepts only auto, nao, sim, conservador, agressivo, equilibrado, maximo, cruzado or total: %r"
            % (v_lk,)
        )
    v_sa = opcoes.get("prefill_NPU_saida")
    if v_sa is not None and v_sa not in (
        "auto", "nao", "parcial", "hibrido", "misto", "antecipado", "total", "adaptativo"
    ):
        raise ValueError(
            "prefill_NPU_saida accepts only auto, nao, parcial, hibrido, misto, antecipado, total or adaptativo: %r"
            % (v_sa,)
        )
    v_hc = opcoes.get("prefill_NPU_hc_baixo")
    if v_hc is not None and v_hc not in ("auto", "sim", "nao"):
        raise ValueError("prefill_NPU_hc_baixo accepts only auto, sim or nao: %r" % (v_hc,))
    v_ml = opcoes.get("prefill_NPU_moe_lotes")
    if v_ml is not None and v_ml not in ("auto", "eco"):
        if "x" in v_ml:
            s_l, _, s_m = v_ml.partition("x")
            if s_m not in ("256", "512"):
                raise ValueError("prefill_NPU_moe_lotes M_tile suffix accepts only x256 or x512: %r" % (v_ml,))
        else:
            s_l = v_ml
        if not s_l.isdecimal() or len(s_l) > 9 or not (0 <= int(s_l) <= MAX_LOTES_MOE_NPU_HOST):
            raise ValueError(
                "prefill_NPU_moe_lotes requires an integer from 0 to %d (optionally with x256 or x512), auto or eco: %r"
                % (MAX_LOTES_MOE_NPU_HOST, v_ml)
            )


def pedaco_M8B(opcoes: dict) -> int:
    """Tamanho P das linhas do prefill grande com o M8B na troca em lote (`prefill_pedaco_M8B=<P>`).

    @param opcoes opções chave=valor do argv.
    @return int P, múltiplo de 2048, de PEDACO_M8B_MINIMO a PEDACO_M8B_MAXIMO e dentro do `contexto` do argv.
    @throws ValueError opção ausente ou fora do contrato do HOST.
    @llmdoc Obrigatória com `prefill_M8B=sim` no lote: é a arena fixa do executor grande (RESPOSTA-D15, divergência 2).
            A faixa é a mesma da leitura da opção no HOST (`mk395_host.cpp`: múltiplo de 2048 de 4096 a 32768, e
            pedaço dentro do contexto): um P que o HOST recusa derrubaria a troca antes da prontidão, então a recusa
            vem antes, no construtor.
    """
    texto = opcoes.get("prefill_pedaco_M8B")
    if texto is None:
        raise ValueError("batch session with prefill_M8B=sim requires prefill_pedaco_M8B=<P> in the argv (fixed M8B arena)")
    if (not texto.isdecimal() or int(texto) < PEDACO_M8B_MINIMO or int(texto) > PEDACO_M8B_MAXIMO
            or int(texto) % 2048):
        raise ValueError("prefill_pedaco_M8B must be a multiple of 2048 from %d to %d: %r"
                         % (PEDACO_M8B_MINIMO, PEDACO_M8B_MAXIMO, texto))
    contexto = opcoes.get("contexto")
    if contexto is not None and contexto.isdecimal() and int(texto) > int(contexto):
        raise ValueError("prefill_pedaco_M8B=%s above contexto=%s" % (texto, contexto))
    return int(texto)


def conferir_prontidao_lote(linha: str, capacidade: int) -> None:
    """Confere que a linha de prontidão é do motor em lote com a capacidade pedida e o prefixo guardado por vaga.

    @param linha linha de prontidão lida do stderr (sem a quebra).
    @param capacidade capacidade configurada no servidor.
    @return None
    @throws ErroProtocoloLote linha que não termina em ` lote=<N> prefixo=vaga` com o N pedido.
    @llmdoc Chamada antes da primeira linha do protocolo: um motor fora do lote (sem `serve_lote`) não entende
            `entrar` e morreria com a troca aberta, contaminando o residente. Pela mesma razão, um HOST que não guarda
            o prefixo não pode receber `entrar ... reaproveitar=` nem o plano cortado na guarda.
    """
    if not linha.startswith(MARCA_PRONTO_LOTE):
        raise ErroProtocoloLote("readiness line outside serve MTP: %r" % linha)
    campos = linha.split()
    valores = [campo.partition("=")[2] for campo in campos if campo.startswith("lote=")]
    if valores != [str(capacidade)]:
        raise ErroProtocoloLote("session engine did not declare lote=%d at readiness (the DLL is not the juxtaposed "
                                "batch one or was linked with another capacity): %r" % (capacidade, linha))
    prefixos = [campo for campo in campos if campo.startswith("prefixo=")]
    if prefixos != [MARCA_PRONTO_PREFIXO] or campos[-2:] != ["lote=%d" % capacidade, MARCA_PRONTO_PREFIXO]:
        raise ErroProtocoloLote("session engine did not declare `lote=%d %s` at the end of readiness (the batch DLL does not "
                                "keep the per-slot prefix): %r" % (capacidade, MARCA_PRONTO_PREFIXO, linha))


def ler_lugares_radix(linha: str) -> int:
    """Lugares da árvore Radix que o motor dos Qwen alocou, publicados na linha de prontidão (`radix_lugares=<n>`).

    @param linha linha de prontidão lida do stderr (sem a quebra).
    @return int nós que a árvore consegue guardar; 0 quando não sobrou memória para ela.
    @throws ErroProtocoloLote campo ausente, repetido ou malformado.
    @llmdoc O motor pode alocar menos lugares do que pede, por falta de memória; só ele sabe o número. Um espelho maior
            promete prefixos já descartados, e um menor recalcula prefixos que ainda existem.
    """
    valores = [campo.partition("=")[2] for campo in linha.split() if campo.startswith("radix_lugares=")]
    if len(valores) != 1 or not valores[0].isdecimal():
        raise ErroProtocoloLote("session engine did not declare radix_lugares=<n> at readiness (the engine library is "
                                "older than this server; run napkin pull or napkin build): %r" % linha)
    return int(valores[0])


def ler_kv_pool_paginas(linha: str) -> int | None:
    """Extrai `kv_pool_paginas=<P>` publicado na linha de prontidão do motor em lote, se presente.

    @param linha linha de prontidão lida do stderr (sem a quebra).
    @return int | None número de páginas físicas do pool KV compartilhado, ou None sem o campo.
    @throws ErroProtocoloLote se `kv_pool_paginas=` estiver malformado ou repetido.
    """
    valores = [campo.partition("=")[2] for campo in linha.split() if campo.startswith("kv_pool_paginas=")]
    if not valores:
        return None
    if len(valores) > 1 or not valores[0].isdecimal() or int(valores[0]) < 256:
        raise ErroProtocoloLote("invalid kv_pool_paginas field at readiness: %r" % linha)
    return int(valores[0])


def ler_mtp_max_prontidao(linha: str) -> int | None:
    """Extrai `mtp_max=<M>` publicado na linha de prontidão do motor em lote, se presente.

    @param linha linha de prontidão lida do stderr (sem a quebra).
    @return int | None teto `1..16` aceito por `mtp_lote` no motor vivo, ou None em binários anteriores sem o campo.
    @throws ErroProtocoloLote se `mtp_max=` estiver malformado, repetido ou fora de `1..16`.
    @llmdoc Permite enviar `limite = 8` nos motores Qwen com `T = 8` (Prompt Lookup `lk7`, neural `T = 8` e `DFlash2`)
            mesmo quando `dflash2_pesos` está ausente (ex.: 48/64 GB), mantendo `4` em binários legados sem o campo.
    """
    valores = [campo.partition("=")[2] for campo in linha.split() if campo.startswith("mtp_max=")]
    if not valores:
        return None
    if len(valores) > 1 or not valores[0].isdecimal() or not (1 <= int(valores[0]) <= 16):
        raise ErroProtocoloLote("invalid mtp_max field at readiness: %r" % linha)
    return int(valores[0])


OPCAO_IMAGEM = "imagem_linhas_max"
"""Opção do argv da troca em lote com que o residente da V3 aceita linhas `imagem` (`imagem_linhas_max=<N>`: até N
tokens de imagem por requisição)."""
TOKENS_TEXTO_DEPOIS_DA_IMAGEM = 4
"""Tokens de texto que o residente da V3 exige depois da última imagem do prompt."""


def linhas_imagem_max(argv: list[str]) -> int | None:
    """Limite de tokens de imagem por requisição que a troca aceita, pelo argv dela.

    @param argv argv da troca em lote.
    @return int N de `imagem_linhas_max=<N>`, ou None sem a opção (a troca recusa toda linha `imagem`).
    @throws ValueError opção repetida ou com valor que não é inteiro positivo.
    @llmdoc O argv é montado pelo servidor a partir do manifesto do perfil, então a capacidade de imagem é conhecida
            antes de abrir a troca: sem a opção, o pedido com imagem é recusado com 400 `vision_missing` sem tocar no
            residente.
    """
    valores = [a.partition("=")[2] for a in argv if a.partition("=")[0] == OPCAO_IMAGEM]
    if not valores:
        return None
    if len(valores) > 1 or not valores[0].isdecimal() or not int(valores[0]):
        raise ValueError("%s outside the contract in the session argv: %r" % (OPCAO_IMAGEM, valores))
    return int(valores[0])


FONTE_IMAGEM_PREFIXO = "prefixo"
"""Fonte da linha `imagem` sem dado, para a imagem que termina inteira antes da base G confirmada pelo `entrou`: o KV
dela já está no prefixo reaproveitado, a torre não roda de novo e o residente confere a assinatura dela contra a do
prefixo guardado."""
RECUSAS_IMAGEM_DO_PEDIDO = ("above imagem_linhas_max", "above the tower cap", "above the tower reservation",
                            "above the tower reserved memory")
"""Trechos dos motivos de `recusado_seq` à linha `imagem` que vêm do tamanho do pedido (host_win/lote_justaposto.h,
atender_imagem e atender_imagem_pixels, e torre_visao_serve_hip.h, motivo_recusa): o cliente resolve mandando menos
imagens ou imagens menores. Qualquer outro motivo é do servidor ou da troca."""


def recusa_imagem_do_pedido(motivo: str) -> bool:
    """Diz se a recusa da linha `imagem` é pelo tamanho do pedido (400) ou um defeito do servidor (5xx).

    @param motivo texto do `recusado_seq <s> <motivo>`.
    @return bool verdadeiro com um dos trechos de RECUSAS_IMAGEM_DO_PEDIDO.
    @llmdoc Seção que o residente não abre, seção fechada, tamanho ou CRC-32 dos pixels diferente, fonte pixels ou torre
            ausente na troca, fontes misturadas e forma da linha são falhas do lado do servidor: o pedido do cliente
            estava certo e repeti-lo não resolve, então a resposta não pode ser o 400 de pedido inválido.
    """
    return any(trecho in motivo for trecho in RECUSAS_IMAGEM_DO_PEDIDO)


@dataclass(frozen=True)
class ImagemLinha:
    """Uma linha `imagem` da sequência (contrato do residente da V3, seção 2).

    @llmdoc `inicio`: slot do primeiro `<|image_pad|>` no prompt expandido; `t`, `h`, `w`: grade do LLM depois da
            fusão 2×2 (a imagem ocupa h·w slots em ordem de linha); `hash`: hash de conteúdo em uint64; `fonte`: o
            texto da fonte dos vetores depois do hash (o servidor manda `pixels <seção> <deslocamento> <bytes>`, com
            os `pixel_values` BF16 numa seção de memória compartilhada do Windows, ou FONTE_IMAGEM_PREFIXO para a
            imagem inteira antes da base reaproveitada).
    """

    inicio: int
    t: int
    h: int
    w: int
    hash: int
    fonte: str
    comprimento: int | None = None

    @property
    def fim_prompt(self) -> int:
        """Posição exclusiva de término da imagem no prompt expandido.

        @return int `inicio + comprimento` (Pixtral `h * (w + 1)`), ou `inicio + t * h * w` (Qwen).
        @llmdoc Garante que imagens Pixtral com separadores `[IMG_BREAK]`/`[IMG_END]` cruzando uma fronteira `G` de
                prefixo nunca sejam tratadas como inteiramente anteriores à base.
        """
        return self.inicio + (self.comprimento if self.comprimento is not None else self.t * self.h * self.w)


def linha_imagem(vaga: int, imagem: ImagemLinha) -> str:
    """Linha `imagem <s> <inicio> <t> <h> <w> <hash> <fonte>`.

    @param vaga vaga da sequência.
    @param imagem dados da imagem.
    @return str linha sem a quebra, com o hash em hexadecimal minúsculo sem zeros à esquerda (1 a 16 dígitos).
    @throws ValueError t diferente de 1, grade nula, hash fora de 64 bits ou fonte vazia.
    @llmdoc Vai entre o `entrou <s>` e a primeira linha do prompt, uma por imagem, em ordem de slot.
    """
    if (imagem.t != 1 or imagem.h < 1 or imagem.w < 1 or imagem.inicio < 0 or not 0 <= imagem.hash < 1 << 64
            or not imagem.fonte.strip()):
        raise ValueError("image outside the contract: %r" % (imagem,))
    return "imagem %d %d %d %d %d %x %s" % (vaga, imagem.inicio, imagem.t, imagem.h, imagem.w, imagem.hash,
                                             imagem.fonte)


def ler_imagem(resposta: str, vaga: int, linhas: int) -> None:
    """Confere a resposta de `imagem`.

    @param resposta resposta do motor, sem espaços nas pontas.
    @param vaga vaga da linha.
    @param linhas linhas de vetor declaradas até esta imagem, inclusive (soma de h·w).
    @return None quando a resposta é `imagem <s> <linhas>`.
    @throws RecusaSequencia `recusado_seq <s> <motivo>` (a vaga volta a livre); RecusaLinha `recusado <motivo>`;
            ErroProtocoloLote qualquer outra resposta.
    @llmdoc Só `recusado_seq` devolve a vaga a livre (contrato da V3); `recusado` não executa nada, mas chega com a
            vaga já aberta pelo `entrou`, e o condutor o trata como falha fatal (`CondutorLote._enviar_imagens`).
    """
    conferir_recusas(resposta, vaga)
    if resposta.split() != ["imagem", str(vaga), str(linhas)]:
        raise ErroProtocoloLote("out-of-protocol response to image of slot %d (%d rows): %r"
                                % (vaga, linhas, resposta))


TEMPERATURA_MINIMA_ESTOCASTICA = 1e-5
"""Piso positivo para amostragem estocástica (temperaturas menores caem em greedy `T = 0`, evitando `1/T = +Inf`)."""
LOGPROBS_MAXIMO = 20
"""Maior `logprobs=<k>` do `entrar` (o `LOGPROBS_MAXIMO` de `amostragem_estocastica_m16.h`)."""


def linha_entrar(vaga: int, total: int, maximo: int, base: int = 0, fnv: int | None = None,
                 temperatura: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                 seed: int | None = None, logprobs: int = 0) -> str:
    """Linha `entrar <s> <total> <maximo>`, com `reaproveitar=<G> fnv=<hex>`, amostragem estocástica e `logprobs=<k>`
    opcionais.

    @param vaga vaga livre do lote.
    @param total tokens do prompt (>= 1).
    @param maximo limite de saída já conferido contra o contexto (>= 1).
    @param base 0 (recalcula desde o início) ou G, a posição do prefixo guardado na vaga (só com o prefixo por vaga).
    @param fnv `fnv1a64_prefixo` dos G primeiros elementos da chave do prompt (o `fnv1a64_ids` dos ids no texto puro);
           obrigatório com base positiva e proibido com base 0.
    @param temperatura `< 1e-5` (greedy determinístico bit-exato, sem campos extras na linha) ou `[1e-5, 100]` (estocástico).
    @param top_p núcleo de massa acumulada em (0, 1] (enviado somente com `temperatura >= 1e-5` e `top_p < 1`).
    @param top_k corte top-K inteiro em `[0, 2^32-1]` (enviado somente com `temperatura >= 1e-5` e `top_k > 0`).
    @param seed semente Philox-4x32-10 de 64 bits (enviada somente com `temperatura >= 1e-5` e `seed is not None`).
    @param logprobs log-probabilidades por token, de 1 a LOGPROBS_MAXIMO (0 = nenhuma, sem o campo na linha).
    @return str linha sem a quebra.
    @throws ValueError valores fora do contrato.
    @llmdoc Com `temperatura < 1e-5`, `base == 0` e `logprobs == 0`, a linha é byte a byte idêntica ao contrato original.
    """
    if isinstance(logprobs, bool) or not isinstance(logprobs, int) or not (0 <= logprobs <= LOGPROBS_MAXIMO):
        raise ValueError("entrar logprobs outside [0, %d]: %r" % (LOGPROBS_MAXIMO, logprobs))
    if vaga < 0 or total < 1 or maximo < 1:
        raise ValueError("entrar outside the contract: vaga=%r total=%r maximo=%r" % (vaga, total, maximo))
    if isinstance(temperatura, bool) or not isinstance(temperatura, (int, float)) or not (0.0 <= float(temperatura) <= 100.0):
        raise ValueError("entrar temperature outside [0, 100]: %r" % (temperatura,))
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0):
        raise ValueError("entrar top_p outside (0, 1]: %r" % (top_p,))
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 0xFFFFFFFF):
        raise ValueError("entrar top_k outside [0, 2^32-1]: %r" % (top_k,))
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < (1 << 64))):
        raise ValueError("entrar seed outside [0, 2^64-1]: %r" % (seed,))
    if not base:
        if fnv is not None:
            raise ValueError("entrar with base 0 does not take fnv")
        partes = ["entrar %d %d %d" % (vaga, total, maximo)]
    else:
        if base < 0 or base >= total or fnv is None or not 0 <= fnv < 1 << 64:
            raise ValueError("entrar with reuse outside the contract: base=%r total=%r fnv=%r" % (base, total, fnv))
        partes = ["entrar %d %d %d reaproveitar=%d fnv=%016x" % (vaga, total, maximo, base, fnv)]
    temp_f = float(temperatura)
    if temp_f >= TEMPERATURA_MINIMA_ESTOCASTICA:
        partes.append("temp=%.6g" % temp_f)
        if float(top_p) < 1.0:
            partes.append("top_p=%.6g" % float(top_p))
        if top_k > 0:
            partes.append("top_k=%d" % top_k)
        if seed is not None:
            partes.append("seed=%d" % seed)
    if logprobs:
        partes.append("logprobs=%d" % logprobs)
    return " ".join(partes)


def linha_bloco(vaga: int, posicao: int, tokens: Iterable[int]) -> str:
    """Linha `bloco <s> <posicao> <ids...>`.

    @param vaga vaga da sequência.
    @param posicao posição do primeiro token do bloco.
    @param tokens IDs do bloco (2 ou mais).
    @return str linha sem a quebra.
    @llmdoc Mesmo bloco do lote 1, com a vaga à frente.
    """
    return f"bloco {vaga:d} {posicao:d} {' '.join(map(str, tokens))}"


def linha_passo(vaga: int, token: int, posicao: int) -> str:
    """Linha `passo <s> <id> <posicao>`.

    @param vaga vaga da sequência.
    @param token ID do prompt, ou o último token gerado no decode com log-probabilidades.
    @param posicao posição do token.
    @return str linha sem a quebra.
    @llmdoc Cauda M1 do prefill e decode das sequências com `logprobs`; o decode das outras vai sempre por `mtp_lote`.
    """
    return "passo %d %d %d" % (vaga, token, posicao)


def linha_mtp_lote(entradas: list[tuple[int, int, int, int]], *, limite_max: int = LIMITE_MTP_LOTE) -> str:
    """Linha `mtp_lote` com uma entrada (vaga, âncora, posição, limite) por sequência.

    @param entradas lista não vazia de (vaga, ancora, posicao, limite), vagas distintas.
    @param limite_max teto permitido para `limite` (`LIMITE_MTP_LOTE = 8` padrão, `16` para `DFlash2 T = 16`).
    @return str linha sem a quebra.
    @throws ValueError lista vazia, vaga repetida ou limite fora de `1..limite_max`.
    @llmdoc A ordem da resposta é a ordem desta lista.
    """
    if not entradas:
        raise ValueError("mtp_lote requires at least one sequence")
    if isinstance(limite_max, bool) or not isinstance(limite_max, int) or not (1 <= limite_max <= LIMITE_MTP_LOTE_T16):
        raise ValueError("invalid limite_max for mtp_lote: %r" % (limite_max,))
    vagas = [e[0] for e in entradas]
    if len(set(vagas)) != len(vagas):
        raise ValueError("mtp_lote with a repeated slot: %r" % vagas)
    if any(not 1 <= e[3] <= limite_max for e in entradas):
        raise ValueError("mtp_lote limit outside 1..%d: %r" % (limite_max, entradas))
    return "mtp_lote " + " ".join("%d %d %d %d" % e for e in entradas)


def linha_fim(vaga: int) -> str:
    """Linha `fim <s>`.

    @param vaga vaga da sequência.
    @return str linha sem a quebra.
    @llmdoc Só depois do prompt inteiro consumido.
    """
    return "fim %d" % vaga


def _inteiros(partes: list[str], resposta: str) -> list[int]:
    """Converte campos decimais, recusando o que não for decimal.

    @param partes campos já separados.
    @param resposta resposta inteira, para a mensagem.
    @return list[int]
    @throws ErroProtocoloLote campo não decimal.
    @llmdoc Auxiliar das leituras.
    """
    if not all(p.isdecimal() for p in partes):
        raise ErroProtocoloLote("response with a non-decimal field: %r" % resposta)
    return [int(p) for p in partes]


def conferir_recusas(resposta: str, vaga: int | None) -> None:
    """Levanta a recusa contida na resposta, se houver.

    @param resposta resposta do motor, sem espaços nas pontas.
    @param vaga vaga do comando, ou None no `mtp_lote` (só a recusa da linha inteira vale nele).
    @return None quando a resposta não é recusa.
    @throws RecusaLinha `recusado <motivo>`; RecusaSequencia `recusado_seq <s> <motivo>` da vaga do comando;
            ErroProtocoloLote `recusado_seq` de outra vaga ou no `mtp_lote`.
    @llmdoc Chamada por todas as leituras antes de conferir a resposta de sucesso.
    """
    if resposta == "recusado" or resposta.startswith("recusado "):
        raise RecusaLinha(resposta[len("recusado "):] or "no reason")
    partes = resposta.split(" ", 2)
    if partes[0] == "recusado_seq":
        if vaga is None or len(partes) < 2 or partes[1] != str(vaga):
            raise ErroProtocoloLote("recusado_seq outside the command slot: %r" % resposta)
        raise RecusaSequencia(vaga, partes[2] if len(partes) == 3 and partes[2] else "no reason")


def ler_entrada(resposta: str, vaga: int) -> None:
    """Confere a resposta de `entrar`.

    @param resposta resposta do motor, sem espaços nas pontas.
    @param vaga vaga pedida.
    @return None quando `entrou <s>`.
    @throws RecusaSequencia `recusado_seq <s> <motivo>`; RecusaLinha `recusado <motivo>`; ErroProtocoloLote
            qualquer outra resposta.
    @llmdoc As recusas não são fatais para a troca; o resto é.
    """
    conferir_recusas(resposta, vaga)
    if resposta.split() != ["entrou", str(vaga)]:
        raise ErroProtocoloLote("out-of-protocol response to entrar %d: %r" % (vaga, resposta))


def ler_argmax(
    resposta: str,
    vaga: int,
    vocabulario: int | None = None,
    *,
    aceitar_omitido: bool = False,
) -> int | None:
    """Confere `argmax <s> <id>` (ou `argmax <s> omitido` quando `aceitar_omitido=True`) e devolve o ID.

    @param resposta resposta do motor.
    @param vaga vaga do comando.
    @param vocabulario tamanho do vocabulário, ou None para não conferir.
    @param aceitar_omitido permite `argmax <s> omitido` (devolvendo None) apenas em blocos intermediários do prompt.
    @return int | None argmax válido, ou None quando omitido num bloco intermediário autorizado.
    @throws RecusaSequencia `recusado_seq` (vaga livre, erro de plano na primeira linha do prompt ou, na rota NPU,
            primeira linha de um prompt com prefixo NPU enquanto outra vaga tem o dela aberto); RecusaLinha
            `recusado`; ErroProtocoloLote resposta fora do contrato, `omitido` não autorizado, de outra vaga ou ID fora
            do vocabulário.
    @llmdoc Resposta de `bloco` e `passo`.
    """
    conferir_recusas(resposta, vaga)
    partes = resposta.split()
    if len(partes) != 3 or partes[0] != "argmax":
        raise ErroProtocoloLote("out-of-protocol response to bloco/passo: %r" % resposta)
    if aceitar_omitido and partes[2] == "omitido":
        (vaga_lida,) = _inteiros([partes[1]], resposta)
        if vaga_lida != vaga:
            raise ErroProtocoloLote("argmax of slot %d in the response to a command of slot %d" % (vaga_lida, vaga))
        return None
    vaga_lida, token = _inteiros(partes[1:], resposta)
    if vaga_lida != vaga:
        raise ErroProtocoloLote("argmax of slot %d in the response to a command of slot %d" % (vaga_lida, vaga))
    if vocabulario is not None and token >= vocabulario:
        raise ErroProtocoloLote("argmax %d outside the vocabulary" % token)
    return token


def ler_argmax_logprobs(resposta: str, vaga: int, vocabulario: int | None, quantidade: int
                        ) -> tuple[int, list[tuple[int, float]]]:
    """Confere `argmax <s> <id> logprobs=<id>:<lp>,<id1>:<lp1>,...` e devolve o ID e as log-probabilidades.

    @param resposta resposta do motor a uma linha com cabeça de uma sequência aberta com `logprobs=<quantidade>`.
    @param vaga vaga do comando.
    @param vocabulario tamanho do vocabulário, ou None para não conferir.
    @param quantidade `k` pedido no `entrar`.
    @return tuple (ID, lista de `(ID, log-probabilidade)`: a do token devolvido e depois as `quantidade` maiores).
    @throws as de `ler_argmax`; ErroProtocoloLote campo ausente, malformado, com outra contagem, com ID fora do
            vocabulário, com valor positivo ou não finito, ou que não começa no token devolvido.
    @llmdoc O valor pode passar de zero só pelo arredondamento do log-softmax: acima de 1e-6 é erro, abaixo vira 0.
    """
    conferir_recusas(resposta, vaga)
    cabeca, separador, campo = resposta.partition(" logprobs=")
    token = ler_argmax(cabeca, vaga, vocabulario)
    itens = []
    for item in campo.split(",") if separador else ():
        texto_id, _, texto_valor = item.partition(":")
        (ident,) = _inteiros([texto_id], resposta)
        try:
            valor = float(texto_valor)
        except ValueError:
            raise ErroProtocoloLote("logprobs with a non-numeric value: %r" % resposta) from None
        if not math.isfinite(valor) or valor > 1e-6 or (vocabulario is not None and ident >= vocabulario):
            raise ErroProtocoloLote("logprobs outside the contract: %r" % resposta)
        itens.append((ident, min(0.0, valor)))
    if len(itens) != quantidade + 1 or itens[0][0] != token:
        raise ErroProtocoloLote("response without the %d requested logprobs: %r" % (quantidade, resposta))
    return token, itens


def ler_aceitos_e_propostos_lote(
    resposta: str,
    entradas: list[tuple[int, int, int, int]],
) -> tuple[list[list[int]], list[int] | None]:
    """Confere `aceitos_lote` (com sufixo opcional ` propostos=<p0>,<p1>,...`) contra as entradas pedidas.

    @param resposta resposta do motor, sem espaços nas pontas.
    @param entradas as mesmas `(vaga, ancora, posicao, limite)` do pedido.
    @return tuple[list[list[int]], list[int] | None] `(saida, propostos)` onde `saida` contém os tokens comprometidos de
            cada entrada na ordem do pedido (`1..limite` cada) e `propostos` é a lista de inteiros `p_i` de
            ` propostos=<p0>,<p1>,...` (ou `None` quando o motor não enviou o sufixo).
    @throws RecusaLinha `recusado <motivo>` (linha recusada inteira, nenhuma vaga executou); ErroProtocoloLote resposta
            fora do contrato: palavra-chave, ordem das vagas, contagem fora de `1..limite`, campos sobrando,
            `recusado_seq`, ou sufixo `propostos=` malformado / com contagem diferente de `len(entradas)` / fora de
            `[(len(saida[i]) - 1), max(0, limite - 1)]`.
    @llmdoc Motores que modulam dinamicamente o comprimento de rascunho por vaga (ex.: `T = 8` vs cooldown `T = 1` no
            Muse Glimmer 1.5) reportam `propostos=` para que a taxa `mtp_acceptance` reflita os drafts reais.
    """
    conferir_recusas(resposta, None)
    cabeca, separador, campo_prop = resposta.partition(" propostos=")
    partes = cabeca.split()
    if not partes or partes[0] != "aceitos_lote":
        raise ErroProtocoloLote("out-of-protocol response to mtp_lote: %r" % resposta)
    numeros = _inteiros(partes[1:], resposta)
    saida, i = [], 0
    for vaga, _ancora, _posicao, limite in entradas:
        if i + 2 > len(numeros) or numeros[i] != vaga:
            raise ErroProtocoloLote("aceitos_lote out of request order (expected slot %d): %r" % (vaga, resposta))
        n = numeros[i + 1]
        if not 1 <= n <= limite or i + 2 + n > len(numeros):
            raise ErroProtocoloLote("count outside the contract on slot %d: %r" % (vaga, resposta))
        saida.append(numeros[i + 2:i + 2 + n])
        i += 2 + n
    if i != len(numeros):
        raise ErroProtocoloLote("aceitos_lote with leftover fields: %r" % resposta)
    if not separador:
        return saida, None
    partes_prop = campo_prop.split(",")
    if len(partes_prop) != len(entradas):
        raise ErroProtocoloLote("aceitos_lote propostos count differs from request entries: %r" % resposta)
    propostos = _inteiros(partes_prop, resposta)
    for idx, (tokens_seq, (_vaga, _ancora, _posicao, limite), prop) in enumerate(zip(saida, entradas, propostos)):
        min_prop = len(tokens_seq) - 1
        max_prop = max(0, limite - 1)
        if not (min_prop <= prop <= max_prop):
            raise ErroProtocoloLote(
                "aceitos_lote propostos[%d]=%d outside [%d, %d]: %r"
                % (idx, prop, min_prop, max_prop, resposta)
            )
    return saida, propostos


def ler_aceitos_lote(resposta: str, entradas: list[tuple[int, int, int, int]]) -> list[list[int]]:
    """Confere `aceitos_lote` contra as entradas pedidas e devolve os tokens de cada uma.

    @param resposta resposta do motor.
    @param entradas as mesmas (vaga, ancora, posicao, limite) do pedido.
    @return list[list[int]] tokens comprometidos de cada entrada, na ordem do pedido (de 1 a `limite` cada).
    @throws RecusaLinha `recusado <motivo>` (linha recusada inteira, nenhuma vaga executou); ErroProtocoloLote
            resposta fora do contrato: palavra-chave, ordem das vagas, contagem fora de 1..limite, campos sobrando,
            `propostos=` inválido ou `recusado_seq`.
    @llmdoc Cada lista tem a semântica da resposta `aceitos <n> ...` do lote 1. Delega integralmente a
            `ler_aceitos_e_propostos_lote` para preservar compatibilidade com chamadores existentes.
    """
    return ler_aceitos_e_propostos_lote(resposta, entradas)[0]


def ler_fim(resposta: str, vaga: int) -> None:
    """Confere `fim <s>`.

    @param resposta resposta do motor.
    @param vaga vaga encerrada.
    @return None
    @throws RecusaSequencia `recusado_seq` (fim antes do prompt inteiro, vaga livre); RecusaLinha `recusado`;
            ErroProtocoloLote resposta diferente de `fim <s>`.
    @llmdoc Depois dela a vaga está livre no motor. O condutor só manda `fim` com o prompt consumido; uma recusa aqui
            é tratada por ele como fatal.
    """
    conferir_recusas(resposta, vaga)
    if resposta.split() != ["fim", str(vaga)]:
        raise ErroProtocoloLote("engine did not confirm the end of slot %d: %r" % (vaga, resposta))
