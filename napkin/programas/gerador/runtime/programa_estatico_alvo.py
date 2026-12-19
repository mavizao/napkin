"""Gerador do programa estático (modo CADEIA de produção) por alvo, com estatísticas e identidade em bytes.

Responsabilidades:
- `opcoes_do_perfil`: argumentos do gerador único do passo (passo_composto_r33_mi300.grafo_passo_composto), contextos
  e chaves do plano QSA a partir do perfil de produção do alvo (perfil_producao_mi300.opcoes), sem opção órfã;
- `gerar_grafo`: o programa de uma forma do alvo: 'target' (o grupo target do serving, cabeça P4, como o t1c0 do
  MI300) ou 'passo' (passo único com o embedding, as 48 camadas, a cabeça, a verificação MTP e as passadas do draft);
  no gfx1151, 'decode-m1-draft' é o decode M1 com as 3 passadas do draft do MTP a16 encadeadas (draft_mtp_a16_395);
  'verify-m4', 'draft-passo-m1' e 'publicar-m4' separam alvo/aceite, draft individual e publicação PLE para o host;
  'draft-passo-m1x3' é o recorte d1..d3 (os três drafts do passo MTP num lançamento, mesmas tarefas);
- `custos_395`: custo por tarefa do HEFT no gfx1151 (custo fixo por tarefa + bytes de peso / banda por CTA) [E];
- `planejar`: o plano por CTA (cadeia_estatica_mi300.Plano, família producao, atribuição por lista) e a conferência
  do próprio gerador (`Plano.conferir`: cobertura única, pais de nível menor, ordem por CTA, grupos);
- `estatisticas`: tarefas por classe, níveis, largura por nível, profundidade do caminho crítico, tarefas por CTA por
  nível, bytes de peso por passo no formato do 395 (INT8 por canal, router BF16, experts MXFP4), os bytes de estado da
  GDN (ReplaySSM exato, §9.gdnrec) e o tempo estimado [E] a BANDA_GBS;
- `gravar`: MKG1 e as tabelas do plano (npz) fora do repositório, com o SHA-256 de cada um, e, no gfx1151, o
  manifesto dos buffers que o host lê (`gravar_manifesto_395`: nomes dos bancos do plano de carga do HOST-SERVE e os
  nomes fixos de BUFFERS_FIXOS_395, como `global.token_entrada` e `global.argmax`).

CLI: `python -m runtime.programa_estatico_alvo --alvo gfx1151 --forma decode-m4 --saida PASTA [--json F]
[--conferencia]` (conferência = logits F32).
Sem GPU nem Torch: só descritores, plano e contas. O alvo é o do argumento (exportado como MK_ALVO_GPU antes de
importar os emissores, que resolvem o alvo no import).

@package napkin.programas.gerador.runtime
@llmdoc Nos alvos CDNA a forma 'target' reproduz o plano do serving (cadeia_producao_serving_mi300.anexar, caminho
    smoke: entradas_plano_da_forma + Plano) e serve de prova de identidade do programa (SHA do MKG1 e do plano). Tudo
    que é conta de tempo ou de bytes do 395 é estimativa [E] e vai marcado assim nas estatísticas.
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys
import time

from modelo.dimensoes_modelo import dimensao

# Formas do gerador: (B, T, modo). 'passo' = passo único (saida U6 + MTP com T > 1); 'target' = grupo target do serving.
# 'prefill' = bloco de M tokens de uma requisição (o próprio decode em blocos, PLANO-PORTE-395 §3): sem draft, com a
# cabeça só na última linha.
FORMAS = {'decode-m1': (1, 1, 'passo'), 'decode-m4': (1, 4, 'passo'),
          'prefill-m16': (1, 16, 'prefill'), 'prefill-m32': (1, 32, 'prefill'), 'prefill-m64': (1, 64, 'prefill'),
          'target-m1': (1, 1, 'target'), 'target-m4': (1, 4, 'target'), 'decode-m1-draft': (1, 1, 'passo'),
          'verify-m4': (1, 4, 'verificacao'), 'draft-passo-m1': (1, 1, 'draft'),
          'draft-passo-m1x3': (1, 1, 'draft'), 'publicar-m4': (1, 4, 'publicacao')}
# Formas do draft individual do gfx1151 -> passadas recortadas do decode-m1-draft (as d1..dN, encadeadas no programa).
PASSADAS_RECORTE_DRAFT = {'draft-passo-m1': 1, 'draft-passo-m1x3': 3}
# Formas com as passadas do draft do MTP no regime a16 (STUBS §9.draft) encadeadas depois do decode do alvo (só
# gfx1151): forma -> passadas. O decode M1 sem draft continua a forma 'decode-m1', com o programa de antes.
PASSADAS_DRAFT_A16 = {'decode-m1-draft': 3}

# Flags do perfil -> argumento do grafo_passo_composto (bool).
_FLAG_PASSO = {'--cadeia-moe-r78': 'moe_r78', '--cadeia-moe-agrupado': 'moe_agrupado',
               '--cadeia-moe-fusoes': 'moe_fusoes', '--cadeia-moe-m4': 'moe_m4', '--cadeia-moe-onda': 'moe_onda',
               '--cadeia-moe-onda12': 'moe_onda12', '--cadeia-moe-conferencia': 'moe_conferencia',
               '--cadeia-moe-equilibrio': 'moe_equilibrio', '--cadeia-moe-reuso': 'moe_reuso',
               '--cadeia-gdn-densa-ordem-hipblaslt': 'densa_ordem_hipblaslt',
               '--cadeia-gdn-atualizar-t4-fundido': 'atualizar_t4_fundido',
               '--cadeia-conv-estado-paralelo': 'conv_estado_paralelo',
               '--cadeia-gdn-conv-prep-fundido': 'conv_prep_fundido', '--cadeia-gdn-g2': 'gdn_g2'}
# Flags do perfil -> chave do plano QSA (plano_qsa_u4); seletor_partes leva o valor inteiro.
_FLAG_QSA = {'--cadeia-qsa-atencao-split': 'atencao_split', '--cadeia-qsa-seletor-tarefas': 'seletor_score_tarefas',
             '--cadeia-qsa-score-intercalado': 'score_intercalado', '--cadeia-qsa-indexer-primeiro': 'indexer_primeiro',
             '--cadeia-qsa-qkv-apos-indexer': 'qkv_apos_indexer', '--cadeia-qsa-pooling-unico': 'pooling_unico',
             '--cadeia-qsa-gate-fundido': 'gate_fundido', '--cadeia-qsa-seletor-partes': 'seletor_partes',
             '--cadeia-qsa-fusoes': 'fusoes'}
# Flags do perfil -> chave do contexto R72 do HC (norma_hc_atom_mi300.contexto_r72).
_FLAG_R72 = {'--cadeia-gemm-hc-gsu': 'gemm_hc_gsu', '--cadeia-hc-fusao': 'hc_fusao',
             '--cadeia-hc-deps-precisas': 'hc_deps_precisas', '--cadeia-hc-combine-norma': 'hc_combine_norma',
             '--cadeia-hc-up-misturar': 'hc_up_misturar'}
# Flags do perfil -> contexto da GDN (gdn_composto_u3_mi300.<nome>_ativo).
_FLAG_GDN_CTX = {'--cadeia-gdn-densa-larga': 'densa_larga_ativa', '--cadeia-gdn-fatias': 'fatias_ativa',
                 '--cadeia-pacote-ple': 'pacote_ple_ativo', '--cadeia-gdn-estado-morto': 'estado_morto_ativo',
                 '--cadeia-p4-conv-epilogo': 'p4_conv_epilogo_ativo'}
_FLAG_CABECA = ('--cadeia-cabeca-target', '--cadeia-cabeca-target-faixa', '--cadeia-cabeca-faixa-p4')
_FLAG_ROTEAR = '--cadeia-moe-rotear-partes'

# Modelo de custo do HEFT no gfx1151. Custo fixo por tarefa [M]: o programa sintético desta frente no persistente em
# modo CADEIA de produção (Windows, grid 80, 8113 tarefas de 1 KB) deu o
# passo da mesma CTA sem espera de dado em 10,28–10,48 µs de mediana (fim da cerca -> corpo seguinte 3,84–3,88 µs,
# corpo mínimo 6,0–6,2 µs, cerca 0,28 µs); a fumaça R57 da F4 tinha dado ~11 µs. Banda [M F0]: 212 GB/s (mediana de
# leitura, WSL silent; F3-GDN in_proj 228 GB/s, F3-saída lm_head 205–214 GB/s) até 05/11; desde então 226 GB/s, a
# banda do 395 adotada pela coordenação da frente para o piso e o HEFT, dividida pelas CTAs do grid quando o nível as
# ocupa todas [E: a divisão].
CUSTO_FIXO_US = 10.5
BANDA_GBS = 226.0
# Bytes de estado da GDN por camada, passo e requisição no ReplaySSM exato do gfx1151, pela conta da §9.gdnrec
# (PORTE-GFX1151-STUBS.md) [E]: T1 (CAP 16) 3,82 MB; MTP T4 com aceite 2,06 [E, F5] 4,53 MB; prefill (modo 2, estado
# plano) 6,54 MB por bloco. Chave = T.
ESTADO_GDN_REC_BYTES = {1: 3.82e6, 4: 4.53e6, 16: 6.54e6, 32: 6.54e6, 64: 6.54e6}
# Experts distintos por camada [E] (PLANO-PORTE-395 §5): M = 4 -> 22; M = 1 -> 10 (top-10 de um token); passada do
# draft: 10 (M = B = 1) e, na passada 0 (M = 4), 22.
# M16/M32: limite superior conservador min(512, 10·M), não medição nem interpolação dos outros M.
EXPERTS_DISTINTOS = {1: 10, 4: 22, 8: 40, 16: 160, 32: 320, 64: 300}
_OCULTO, _MOE_I = dimensao('OCULTO'), dimensao('MOE_INTERMEDIARIO')
# W13 U8 [1280,1280] + E8M0 [1280,80] + W2 U8 [2560,320] + E8M0 [2560,20]: dois pesos FP4 por byte e uma escala E8M0
# por grupo de 32.
BYTES_EXPERT_MXFP4 = (2 * _MOE_I * (_OCULTO // 2) + 2 * _MOE_I * (_OCULTO // 32) + _OCULTO * (_MOE_I // 2)
                      + _OCULTO * (_MOE_I // 32))
# Expert do draft (MTP): BF16 no checkpoint -> INT8 por canal (W13 1280x2560 + W2 2560x640 + 4 B por linha), como na
# conta da F3-saída (bytes_passo.py: 10 experts por passada).
BYTES_EXPERT_DRAFT_INT8 = 2 * _MOE_I * _OCULTO + _OCULTO * _MOE_I + 4 * (2 * _MOE_I + _OCULTO)


def _exportar_alvo(alvo):
    """Fixa MK_ALVO_GPU antes de importar os emissores (o U6 resolve o alvo no import).

    @param alvo: nome do alvo
    @return: None
    @throws ValueError: alvo divergente de um MK_ALVO_GPU já exportado ou de um U6 já importado com outro alvo
    """
    atual = os.environ.get('MK_ALVO_GPU')
    if atual and atual != alvo:
        raise ValueError('MK_ALVO_GPU=%s diverge do --alvo %s' % (atual, alvo))
    os.environ['MK_ALVO_GPU'] = alvo
    u6 = sys.modules.get('runtime.saida_composta_u6_mi300')
    if u6 is not None and u6._ALVO_P4 != alvo:
        raise ValueError('U6 importado com o alvo %s; o gerador pede %s' % (u6._ALVO_P4, alvo))


def opcoes_do_perfil(alvo, forma_perfil, *, draft=False):
    """Argumentos do gerador do passo a partir do perfil de produção do alvo.

    @param alvo: alvo da tabela
    @param forma_perfil: forma do perfil ('target-b1' | 'target-b2' | 'draft')
    @param draft: True = só as chaves do plano QSA da forma 'draft' (planos das passadas do draft)
    @return: dict com 'passo' (kwargs bool), 'qsa' (chaves do plano QSA), 'r72' (contexto HC), 'gdn' (contextos GDN),
        'cabeca' (bool), 'rotear_partes' (int), 'ple_ordem' (bool), 'argv' (lista das opções usadas)
    @throws ValueError: flag do perfil sem destino no gerador (nenhuma opção fica órfã)
    @llmdoc A ordem hipBLASLt do key_proj do PLE acompanha a ordem Original da densa GDN (o mesmo flag do perfil).
    """
    from runtime.perfil_producao_mi300 import opcoes
    r = dict(passo={}, qsa={}, r72={}, gdn=[], cabeca=False, rotear_partes=0, ple_ordem=False, argv=[])
    for o in opcoes(alvo, 'draft' if draft else forma_perfil):
        f = o[0]
        r['argv'].append(' '.join(o))
        if f in _FLAG_QSA:
            r['qsa'][_FLAG_QSA[f]] = int(o[1]) if len(o) > 1 else True
        elif draft:
            continue
        elif f in _FLAG_PASSO:
            r['passo'][_FLAG_PASSO[f]] = True
            if f == '--cadeia-gdn-densa-ordem-hipblaslt':
                r['ple_ordem'] = True
        elif f in _FLAG_R72:
            r['r72'][_FLAG_R72[f]] = True
        elif f in _FLAG_GDN_CTX:
            r['gdn'].append(_FLAG_GDN_CTX[f])
        elif f in _FLAG_CABECA:
            r['cabeca'] = True
        elif f == _FLAG_ROTEAR:
            r['rotear_partes'] = int(o[1])
        else:
            raise ValueError('Opção do perfil sem destino no gerador: %s' % (o,))
    return r


def gerar_grafo(alvo, forma, *, conferencia=False, engram_slots=None):
    """Programa (Grafo) da forma no alvo, com as opções do perfil de produção.

    @param alvo: alvo da tabela
    @param forma: chave de FORMAS
    @param conferencia: True = logits do target em F32 para conferir o KLD; só gfx1151, decode/prefill/verify-m4
    @param engram_slots: S do nível quente do Engram (só gfx1151; None = gdn_composto_u3_mi300.ENGRAM_SLOTS_PADRAO)
    @return: (Grafo, dict de metadados da geração: B, T, M, modo, opções, conferencia, passadas_draft_a16)
    @throws ValueError: forma fora de FORMAS, conferência fora do gfx1151/decode/prefill, draft a16 fora do gfx1151 ou forma
        recusada pelos emissores
    @llmdoc 'target' = grupo target do serving (draft=False, cabeça P4, embedding na lista); 'passo' = passo único U6
        (cabeça, verificação MTP e as T-1 passadas do draft no mesmo programa). O serve usa logits BF16; a
        conferência só muda o dtype do binding dos logits (o argmax é o mesmo). As formas de PASSADAS_DRAFT_A16
        (gfx1151) são o decode M1 com as passadas do draft a16 (draft_mtp_a16_395) depois do argmax do alvo.
        verify-m4 = target a16 + CORPO64, histórico PLE preservado; draft-passo-m1 = recorte de d1 com token/hidden
        externos (draft-passo-m1x3: d1..d3 encadeadas, PASSADAS_RECORTE_DRAFT); publicar-m4 = commit PLE separado.
        Essas formas são exclusivas do gfx1151 e exportam manifesto.
    """
    _exportar_alvo(alvo)
    if forma not in FORMAS:
        raise ValueError('Forma %r fora de %s' % (forma, sorted(FORMAS)))
    B, T, modo = FORMAS[forma]
    if modo in ('verificacao', 'draft', 'publicacao') and alvo != 'gfx1151':
        raise ValueError('Programas separados do laço MTP só no gfx1151')
    if modo == 'draft':
        if conferencia:
            raise ValueError('Draft individual usa a cabeça BF16 do serve')
        passadas = PASSADAS_RECORTE_DRAFT[forma]
        g, meta = gerar_grafo(alvo, 'decode-m1-draft', engram_slots=engram_slots)
        g = recortar_draft_m1_395(g, passadas=passadas)
        meta.update(forma=forma, modo=modo, passadas_draft_a16=passadas)
        return g, meta
    if modo == 'publicacao':
        if conferencia:
            raise ValueError('Publicação PLE não tem logits')
        g = gerar_publicacao_ple_m4_395()
        return g, dict(alvo=alvo, forma=forma, B=B, T=T, M=B*T, modo=modo, opcoes=[],
                       conferencia=False, passadas_draft_a16=0)
    if conferencia and (alvo != 'gfx1151' or modo not in ('passo', 'prefill', 'verificacao')):
        raise ValueError('Modo de conferência (logits F32) só no gfx1151, nas formas decode/prefill/verify-m4')
    passadas_a16 = PASSADAS_DRAFT_A16.get(forma, 0)
    if passadas_a16 and alvo != 'gfx1151':
        raise ValueError('Draft a16 encadeado (%s) só no gfx1151' % forma)
    M = B * T
    from runtime import passo_composto_r33_mi300 as pc
    from runtime import gdn_composto_u3_mi300 as u3
    from runtime.norma_hc_atom_mi300 import contexto_r72
    from runtime.moe_composto_u5_mi300 import moe_rotear_partes_ativo
    op = opcoes_do_perfil(alvo, 'target-b1' if B == 1 else 'target-b2')
    def plano_qsa(m, extra):
        """Frame de forma do plano QSA com M linhas; no alvo com recorte, a partição do KV pelo grid."""
        p = dict(pc.plano_qsa_forma(m), **extra)
        from runtime.recorte_grid import recorte_do_alvo
        rc = recorte_do_alvo(alvo)
        if rc is not None:
            from runtime.qsa_composto_u4_mi300 import particao_atencao_recorte
            p['kv_splits'], p['block_n'] = particao_atencao_recorte(m, 2051, rc['qsa_split'])
        return p
    kw = dict(requests=B, tokens_request=T, plano_qsa=plano_qsa(M, op['qsa']), moe=True, ple=True,
              ple_key_ordem_hipblaslt=op['ple_ordem'], validar_estrutura=False, **op['passo'])
    if alvo == 'gfx1151':  # GDN do 395: recorrência integrada com estado ReplaySSM exato (STUBS §9.gdnrec)
        # Validação estrutural ligada: os grupos cooperativos W8A16/W4A16 vão marcados no grafo.
        kw.update(alvo='gfx1151', validar_estrutura=True)
        if engram_slots is not None:
            kw['ple_engram_slots'] = engram_slots
    elif engram_slots is not None:
        raise ValueError('engram_slots só no gfx1151')
    if modo in ('target', 'prefill', 'verificacao'):
        if not op['cabeca']:
            raise ValueError('Forma target/prefill exige a cabeça P4 do perfil')
        kw.update(draft=False, cabeca_target='p4', embedding_target=True)
        if modo == 'verificacao':
            kw['como_serving'] = True
            if conferencia:
                kw['logits_f32'] = True
        if modo == 'prefill' and alvo == 'gfx1151':
            kw['prefill_ultima_linha'] = True
            if conferencia:
                kw['logits_f32'] = True
    else:
        kw['saida'] = True
        if conferencia:
            kw['logits_f32'] = True
        if passadas_a16:
            kw['passadas_draft_a16'] = passadas_a16
        if T > 1:
            qd = opcoes_do_perfil(alvo, None, draft=True)['qsa']
            kw['planos_qsa_draft'] = tuple(plano_qsa(M if k == 0 else B, qd) for k in range(T - 1))
    with ExitStack() as pilha:
        pilha.enter_context(contexto_r72(dict(op['r72'])))
        for nome in op['gdn']:
            pilha.enter_context(getattr(u3, nome)(True))
        if op['rotear_partes']:
            pilha.enter_context(moe_rotear_partes_ativo(op['rotear_partes']))
        g = pc.grafo_passo_composto(**kw)
    if modo == 'verificacao':
        g = preparar_verificacao_m4_395(g)
    return g, dict(alvo=alvo, forma=forma, B=B, T=T, M=M, modo=modo, opcoes=op['argv'], conferencia=conferencia,
                   passadas_draft_a16=passadas_a16)


def recortar_draft_m1_395(g, *, passadas=1):
    """Exporta as primeiras passadas a16 (d1..dN), com entradas externas e buffers compactados.

    @param g: grafo decode-m1-draft do gfx1151
    @param passadas: N passadas recortadas (1 = draft-passo-m1; 3 = draft-passo-m1x3, os três drafts num lançamento)
    @return: Grafo do draft individual, com os grupos cooperativos preservados
    @throws ValueError: passadas fora de 1..3, recorte sem alguma passada, dependência externa não coberta por entrada
        ou grupo incompleto
    @llmdoc Como no owner prova_u3_segmento_mi300.recortar, produtores fora do recorte viram entradas readonly.
        Aqui as dependências internas e a marcação cooperativa são copiadas literalmente: reinferir spans sem os
        grupos introduziria arestas entre CTAs que escrevem itens distintos do mesmo buffer conservador. Só a d1 lê
        de fora (argmax e resíduo do alvo); com N > 1 a dK+1 lê o argmax e o resíduo novo da dK no próprio programa
        (as mesmas tarefas e parâmetros de cada passada, só sem as cópias do host entre lançamentos), e o host lê o
        argmax de cada passada (`global.draft.dK`).
    """
    from dataclasses import replace
    from grafo.descritores import Grafo, Modo, Opcode, Tarefa
    from grafo.validacao import validar
    if passadas not in (1, 2, 3):
        raise ValueError('Recorte do draft a16: passadas 1..3')
    prefixos = tuple('draft::d%d::' % (k + 1) for k in range(passadas))
    sel = [t for t in g.tarefas if t.nome.startswith(prefixos)]
    for p in prefixos:
        if not any(t.nome.startswith(p) for t in sel):
            raise ValueError('Programa sem a passada %s do draft a16' % p)
    ids = {t.id: i for i, t in enumerate(sel)}
    usados = sorted({a.buffer for t in sel for a in t.acessos})
    escritos = {a.buffer for t in sel for a in t.acessos if a.modo & Modo.GRAVAR}
    mapa = {bid: i for i, bid in enumerate(usados)}
    buffers = []
    for bid in usados:
        b = g.buffers[bid]
        categoria = b.categoria if bid in escritos or b.inicializado else 'entrada'
        buffers.append(replace(b, id=mapa[bid], categoria=categoria))
    tarefas = [replace(t, id=ids[t.id], dependencias=tuple(ids[d] for d in t.dependencias if d in ids),
                       acessos=tuple(replace(a, buffer=mapa[a.buffer]) for a in t.acessos)) for t in sel]
    tarefas.append(Tarefa(len(tarefas), 'fim', Opcode.FIM, dependencias=tuple(range(len(tarefas)))))
    grupos = tuple(replace(m, tarefa=ids[m.tarefa], buffer=mapa[m.buffer])
                   for m in g.grupos_cooperativos if m.tarefa in ids)
    r = Grafo(buffers, tarefas, {'programa': 'draft-passo-m1' if passadas == 1 else 'draft-passo-m1x%d' % passadas,
                                 'alvo': 'gfx1151', 'passadas_draft_a16': passadas, 'origem': 'decode-m1-draft'},
              grupos)
    validar(r)
    return r


def preparar_verificacao_m4_395(g):
    """Preserva o histórico PLE durante o target M4; a publicação é outro lançamento.

    @param g: target M4 com CORPO64 emitido pelo owner como_serving
    @return: Grafo com os acessos de histórico da conv a16 somente LER
    @throws ValueError: ausência da conv a16 M4 ou da verificação gulosa
    @llmdoc O target grava normc de quatro tokens, mas não avança os nove BF16 do histórico. O host conserva normc,
        escolhe o prefixo efetivo (inclusive limite da geração) e lança publicar-m4 antes de emitir os tokens.
    """
    from dataclasses import replace
    from grafo.descritores import Modo, Opcode
    from grafo.validacao import validar
    tarefas, convs = [], 0
    for t in g.tarefas:
        if t.opcode == Opcode.CONVOLUCAO and '.ple.conv.a16.' in t.nome:
            if t.parametros.get('TAMANHO') != 4 or len(t.acessos) != 10:
                raise ValueError('Verificação exige conv PLE a16 M4 de dez acessos')
            acessos = list(t.acessos)
            acessos[5] = replace(acessos[5], modo=Modo.LER)
            t = replace(t, acessos=tuple(acessos))
            convs += 1
        tarefas.append(t)
    if not convs or not any(t.parametros.get('CORPO') == 64 for t in tarefas):
        raise ValueError('Verificação M4 sem PLE a16 ou aceite CORPO64')
    r = replace(g, tarefas=tarefas, metadados={**g.metadados, 'ple_publicacao_separada': True})
    validar(r)
    return r


def gerar_publicacao_ple_m4_395():
    """Programa mínimo da publicação do prefixo da PLE a16 M4, sem refazer a verificação.

    @return: Grafo com dez PUBLICAR_ESTADO por faixa de canais e FIM
    @llmdoc Os nomes/formas são os mesmos do verify-m4 para o host aliasar normc e histórico. num_bonus é entrada
        I32[1], 0..3, já limitado pelo host; publica 1+num_bonus tokens. O histórico é o único buffer gravado. Os
        canais da conv da PLE são HC_LARGURA (HC_RAMOS × OCULTO), como CANAIS = PLE_A16_HC × PLE_A16_H no
        operacoes_ple.h.
    """
    from grafo.descritores import Acesso, Construtor, Grafo, Modo, Opcode
    from grafo.validacao import validar
    from runtime.gdn_composto_u3_mi300 import ALIAS_PLE, PLE_A16_CANAIS_CONV, PLE_A16_JANELA
    canais = dimensao('HC_LARGURA')
    c = Construtor()
    x = c.buffer(ALIAS_PLE + '.conv.entrada', (4, canais), 'f32', 'entrada')
    h = c.buffer(ALIAS_PLE + '.ple_conv_state', (1, canais, PLE_A16_JANELA), 'bf16', 'estado')
    nb = c.buffer('mtp.num_bonus', (1,), 'i32', 'entrada')
    for inicio in range(0, canais, PLE_A16_CANAIS_CONV):
        n = min(PLE_A16_CANAIS_CONV, canais - inicio)
        c.tarefa('%s.publicar.a16.c%d' % (ALIAS_PLE, inicio), Opcode.PUBLICAR_ESTADO, requisicao=0,
                 inicio=inicio, quantidade=n,
                 acessos=tuple(Acesso(x.id, Modo.LER, j * canais + inicio, n) for j in range(4))
                 + (Acesso(h.id, Modo.LER_GRAVAR, inicio * PLE_A16_JANELA, n * PLE_A16_JANELA),
                    Acesso(nb.id, Modo.LER, 0, 1)),
                 parametros={'KERNEL': 4, 'DILATACAO': 3, 'CANAIS': canais, 'TAMANHO': 4})
    c.tarefa('fim', Opcode.FIM, dependencias=tuple(range(len(c.tarefas))))
    g = Grafo(c.buffers, c.tarefas, {'programa': 'publicar-m4', 'alvo': 'gfx1151'})
    validar(g)
    return g


def passada_draft(nome):
    """Passada do draft de uma tarefa pelo nome: 'pK' (draft MI300 por passada, `draft::pK::`), 'dK' (draft a16 do
    gfx1151, `draft::dK::`) ou '' (alvo e draft U2 de M único).

    @param nome: nome da tarefa
    @return: str
    """
    import re
    m = re.match(r'^draft::([pd]\d+)::', nome)
    return m.group(1) if m else ''


def _bytes_peso_395(g, t, distintos):
    """Bytes de peso que a tarefa lê no formato do 395 [E] e a chave de deduplicação de cada leitura.

    @param g: Grafo
    @param t: Tarefa
    @param distintos: experts distintos por camada na forma (para os slots do MoE por expert)
    @return: (bytes da tarefa, lista de (chave, início, fim, bytes por elemento, escala por linha, K) para a união)
    @llmdoc INT8 por canal = 1 B por elemento + 4 B de escala por linha de saída (todo 2D BF16 fora do router
        `mlp.gate` [513, 2560], que fica BF16, e o expert compartilhado do draft, BF16 no checkpoint, também INT8 por
        canal); experts do target, inclusive o compartilhado = MXFP4 (0,53125 B por elemento: nibble + E8M0 por 32), com as
        escalas FP8 128x128 do MI300 fora; PLE n-gram (Engram, SSD/RAM) e tabelas RoPE fora (não são peso do
        checkpoint); o embedding lê só as linhas dos ids. O peso por tarefa vem da faixa de saída
        (inicio/quantidade x K, K_QUANTIDADE nas fatias GSU), não do acesso declarado (os tiles HC declaram o peso
        inteiro).
    """
    from grafo.descritores import Modo, Opcode, TAMANHO_DTYPE
    from runtime.gdn_composto_u3_mi300 import ENTRADA_REC_395
    par = t.parametros or {}
    total, faixas = 0.0, []
    passada = passada_draft(t.nome)
    for a in t.acessos:
        b = g.buffers[a.buffer]
        if not (int(a.modo) & int(Modo.LER)) or b.categoria != 'peso':
            continue
        nome = b.nome
        if 'ngram_embedding' in nome or 'rotary_emb' in nome or nome.endswith('weight_scale'):
            continue
        if '.experts.w4a16.' in nome or '.experts.w8a16.' in nome:
            # MoE W4A16 (§9.moe) e W8A16 (§9.moe-w8, experts do MTP): bancos [513][...] com o compartilhado no expert
            # 512; cada uma das P tarefas de GATE_UP/DOWN lê 1/P dos (distintos + 1) experts [E]. A união por passo
            # conta os experts em estatisticas.
            total += (distintos + 1) * (b.elementos // b.forma[0]) * TAMANHO_DTYPE[b.dtype] / int(t.quantidade)
            continue
        if b.resolucao == 'expert_slot':
            blocos = 1
            q = par.get('PARTES') if 'reuso' in t.nome else None
            if q:  # slot q do reuso: blocos q, q+Q, ... abaixo do número de experts distintos [E]
                blocos = len(range(int(t.cabeca), distintos, int(q)))
            # alvo: MXFP4 no target (0,53125 B/elemento); experts do draft BF16 -> INT8 por canal (1 B/elemento)
            total += a.volume * (1.0 if nome.startswith('draft::') else 0.53125) * blocos
            continue
        if t.opcode == Opcode.EMBEDDING:  # uma linha do id da tarefa
            total += b.forma[1] + 4
            faixas.append(((passada, nome, 'emb', t.id), 0, 1, b.forma[1] + 4))
            continue
        e = TAMANHO_DTYPE[b.dtype]
        if nome.endswith('.conv1d.weight') and par.get('ENTRADA_ISOLADA') == ENTRADA_REC_395:
            # Recorrência do gfx1151 (§9.gdnrec): o binding é o peso inteiro [10240·4], mas o corpo lê só os canais da
            # tarefa (CONV-QK: q e k da cabeça K, 256 canais; COLUNAS: o v do grupo, 32), 4 taps F32 cada.
            canais = 256 if t.opcode == Opcode.CONVOLUCAO else 32
            faixas.append(((passada, nome), 0, 1, a.volume * e))  # o vetor inteiro uma vez na união da camada
            total += canais * 4 * e
            continue
        if len(b.forma) != 2:
            faixas.append(((passada, nome), 0, 1, a.volume * e))  # vetor (norma, bias): o acesso inteiro
            total += a.volume * e
            continue
        n_lin, K = b.forma
        if b.dtype == 'fp8':
            e8, esc = 1, 4  # W8A16 já no formato do 395 (binding FP8 de 1 B) + escala F32 por linha (.weight_scale)
        elif b.dtype != 'bf16' or nome.endswith('mlp.gate.weight'):
            e8, esc = e, 0  # router + shared_expert_gate BF16; outros dtypes como estão
        elif 'shared_expert' in nome and not nome.startswith('draft::'):
            e8, esc = 0.53125, 0  # expert compartilhado do target MXFP4 como os roteados (checkpoint Quark)
        else:
            e8, esc = 1, 4  # INT8 por canal: 1 B por elemento + escala F32 por linha
        por_linha = K * e8 + esc
        linhas = int(t.quantidade or 0) if 'K' in par and int(par['K']) == K else 0
        kq = int(par.get('K_QUANTIDADE', K))
        if linhas and a.quantidade == linhas * K:  # acesso já recortado na faixa de linhas da tarefa
            l0 = a.inicio // K
        elif linhas:  # acesso ao peso inteiro (ou à metade gate/up): faixa pela saída da tarefa
            l0 = a.inicio // K + int(t.inicio)
        elif t.opcode == Opcode.MOE_ROTEAR and a.transferidos is not None and a.transferidos % K == 0:
            # ROTEADOR W4A16 (§9.moe): o binding é o router inteiro e o bloco b lê as linhas transferidos/K do bloco
            l0, linhas, kq = int(t.inicio) * (a.transferidos // K), a.transferidos // K, K
        else:
            l0, linhas, kq = a.inicio // K, -(-a.volume // K), K
        grupos = 4 if t.opcode == Opcode.HC_MISTURAR and par.get('HC') == 4 else 1  # up+mix: 4 ramos do HC
        for h in range(grupos):
            faixas.append(((passada, nome), l0 + h * (n_lin // grupos), linhas, por_linha))
        lido = a.transferidos * e8 if a.transferidos is not None else grupos * linhas * (kq * e8 + esc)
        total += lido
    return total, faixas


def _uniao_bytes(faixas):
    """Bytes da união das linhas lidas por (passada, buffer): cada linha de peso lida uma vez por passada [E].

    @param faixas: lista de (chave, linha inicial, linhas, bytes por linha)
    @return: dict chave -> bytes
    @llmdoc As fatias de K (GSU) marcam a linha inteira: todas as fatias de uma linha estão no programa.
    """
    por = defaultdict(list)
    bpl = {}
    for chave, l0, n, b in faixas:
        por[chave].append((l0, l0 + n))
        bpl[chave] = b
    out = {}
    for chave, xs in por.items():
        xs.sort()
        n, ini, fim = 0, None, None
        for a, z in xs:
            if fim is None or a > fim:
                if fim is not None:
                    n += fim - ini
                ini, fim = a, z
            else:
                fim = max(fim, z)
        n += fim - ini
        out[chave] = n * bpl[chave]
    return out


def custos_395(g, S, *, grid, M):
    """Custo por tarefa do HEFT no gfx1151: CUSTO_FIXO_US [M] + bytes de peso / (BANDA_GBS / grid) [E].

    @param g: Grafo
    @param S: ids das tarefas planejadas
    @param grid: grid persistente
    @param M: tokens da forma (experts distintos do MoE por expert)
    @return: dict tarefa -> µs (> 0)
    @llmdoc A banda por CTA supõe o nível ocupando o grid (regime de banda do 395, LICOES §0); nós estreitos ficam
        no custo fixo medido no programa sintético. Sem medida por classe de corpo no 395 ainda: o termo de bytes é [E].
    """
    por_cta = BANDA_GBS * 1e3 / grid  # bytes por µs por CTA
    d = EXPERTS_DISTINTOS[M]
    out = {}
    for t in S:
        b, _ = _bytes_peso_395(g, g.tarefas[t], d)
        out[t] = CUSTO_FIXO_US + b / por_cta
    return out


def planejar(g, alvo, M, *, grid=None):
    """Plano por CTA da família producao (o mesmo do serving) e a conferência do gerador.

    @param g: Grafo
    @param alvo: alvo da tabela
    @param M: tokens da forma
    @param grid: grid persistente (None = AlvoGpu.grid_programa)
    @return: Plano conferido
    @throws ValueError: plano recusado por Plano.conferir
    @llmdoc CDNA: as entradas do serving (entradas_plano_da_forma('target', M): custos medidos no MI300, partida,
        sem_pre, prioridades, folga, leque) — o programa de produção de antes. gfx1151: custos_395, leque do perfil,
        folga do HC (HC_PLANO_PRODUCAO) e sem partida/sem_pre/prioridades medidas (não há medida no 395).
    """
    from runtime.alvo_gpu import alvo as alvo_da_tabela
    from runtime.cadeia_estatica_mi300 import Plano, selecionar, FAMILIAS, classe_target
    from runtime import cadeia_producao_serving_mi300 as sv
    a = alvo_da_tabela(alvo)
    if grid is None:  # CDNA: o grid da captura do serving (grid_smoke = grid_padrao); gfx1151: o da sonda
        grid = a.grid_padrao if alvo in ('gfx942', 'gfx950') else a.grid_programa
    S = selecionar(g, FAMILIAS['producao'][0], (0, 0), familia='producao')
    if alvo in ('gfx942', 'gfx950'):
        ent = sv.entradas_plano_da_forma('target', M)
        sp = ent['spec']
        cu, pa = sp['custos'], sp['partida']
        plano = Plano(g, S, grid, ctas=grid, familia='producao', leque=ent['leque'], atribuicao='lista',
                      custo=lambda nome: cu.get(classe_target(nome), cu.get('outro', 10)),
                      partida=(None if pa is None else lambda nome: pa.get(classe_target(nome), pa.get('outro', 10))),
                      sem_pre=sp['sem_pre'], prioridade=sp['prioridade'], viva_cedo=True, folga=sp['folga'],
                      realocar=sp['realocar'], realocar_cal=sv._cal_por_nome(sp['realocar_cal']),
                      cauda_poda=sp['cauda_poda'], estagios_gdn=ent['estagios_gdn'])
    else:
        leque = sv.leque_producao(env={}, modelo='target')
        plano = Plano(g, S, grid, ctas=grid, familia='producao', leque=leque, atribuicao='lista',
                      custo=custos_395(g, S, grid=grid, M=M), viva_cedo=True, folga=sv.HC_TRECHOS, xcds=1)
    plano.conferir()
    return plano


# Rótulos das formas do gfx1151 da §9.moe e da §9.qsahc (nomes das tarefas dos emissores W4A16/W8A16).
_CLASSES_W8A16_395 = (('.w4a16.roteador.', 'moe_roteador'), ('.w4a16.gate_up.', 'moe_gate_up'),
                      ('.w4a16.down.', 'moe_down'), ('.w4a16.combinar.', 'moe_combinar'),
                      ('self_attn.w8a16.entrada.', 'qsa_entrada'), ('.w8a16.preparar.', 'qsa_preparar'),
                      ('.w8a16.pontuar.', 'qsa_pontuar'), ('.w8a16.selecionar.', 'qsa_selecionar'),
                      ('.w8a16.atender.', 'qsa_atender'), ('self_attn.w8a16.combinar.', 'qsa_combinar'),
                      ('self_attn.w8a16.o_proj.', 'qsa_o_proj'), ('hyper_connection.w8a16.down.', 'hc_down'),
                      ('hyper_connection.w8a16.inject.', 'hc_inject'), ('hyper_connection.w8a16.up.', 'hc_upmix'),
                      ('hyper_connection_mixer.w8a16.down.', 'hc_down'),
                      ('hyper_connection_mixer.w8a16.up.', 'hc_upmix'),
                      ('.mlp.w8a16.roteador.', 'moe_roteador'), ('.mlp.w8a16.gate_up.', 'moe_gate_up'),
                      ('.mlp.w8a16.down.', 'moe_down'), ('.mlp.w8a16.combinar.', 'moe_combinar'))
# Rótulos só das passadas do draft a16 (`draft::dK::`, draft_mtp_a16_395), depois de _CLASSES_W8A16_395; o rótulo final
# leva o prefixo `draft_`.
_CLASSES_DRAFT_A16_395 = (('.combine_inject+', 'hc_combine_norma'), ('.hc_norm.', 'hc_norma'),
                          ('mtp.embedding.', 'embedding'), ('mtp.pre_fc_norm_', 'norma69'), ('mtp.fc_', 'fc68'),
                          ('mtp.fundir.', 'soma66'), ('mtp.lm_head.faixa.', 'cabeca'),
                          ('mtp.lm_head.argmax', 'argmax'))


def classe_programa(nome):
    """Classe da tarefa para as estatísticas: classe_target, com as formas da GDN nomeadas (recorrência do gfx1151:
    CONV-QK, COLUNAS, PORTA; FLA: fla, gates, norma).

    @param nome: nome da tarefa
    @return: str
    @llmdoc Só rótulo de relatório: o custo do plano CDNA continua por classe_target (a GDN FLA cai em gdn_outro lá).
        As tarefas das passadas do draft a16 (`draft::dK::`) levam `draft_` + o rótulo da forma.
    """
    from runtime.cadeia_estatica_mi300 import classe_target
    if passada_draft(nome).startswith('d'):
        resto = nome.split('::', 2)[2]
        for chave, rotulo in _CLASSES_W8A16_395 + _CLASSES_DRAFT_A16_395:
            if chave in resto:
                return 'draft_' + rotulo
        return 'draft_' + classe_target(resto)
    for chave, rotulo in _CLASSES_W8A16_395:
        if chave in nome:
            return rotulo
    if 'hyper_connection' in nome and '.hc_norm' in nome and '.w8a16' not in nome and '::' not in nome:
        if '.combine_inject+' in nome:
            return 'hc_combine_norma'
    c = classe_target(nome)
    if c == 'gdn_outro' or '.rec.' in nome:
        for chave, rotulo in (('.rec.conv.', 'gdn_rec_conv_qk'), ('.rec.colunas.', 'gdn_rec_colunas'),
                              ('.rec.porta.', 'gdn_rec_porta'), ('.fla.', 'gdn_fla'), ('.gates', 'gdn_gates'),
                              ('.norm.', 'gdn_norma'), ('.conv.', 'gdn_conv')):
            if chave in nome:
                return rotulo
    return c


def estatisticas(g, plano, meta):
    """Estatísticas do programa planejado.

    @param g: Grafo
    @param plano: Plano conferido
    @param meta: metadados de gerar_grafo
    @return: dict serializável
    @llmdoc Nível = caminho mais longo do plano (Plano.nivel); profundidade do caminho crítico = número de níveis;
        tarefas por CTA por nível = máximo, sobre as CTAs, das tarefas daquele nível na lista da CTA. Bytes e tempo são
        do modelo do 395 [E]. A memória dos buffers sai por categoria do gerador (exata pelos elementos), com o nível
        quente do Engram separado (o host aloca-o por último no que sobra da GPU).
    """
    M, T = meta['M'], meta['T']
    classe_de = {t: classe_programa(g.tarefas[t].nome) for t in plano.S}
    por_classe = Counter(classe_de.values())
    por_nivel = Counter(plano.nivel[t] for t in plano.S)
    cta_nivel = Counter((plano.cta_de[t], plano.nivel[t]) for t in plano.S if t in plano.cta_de)
    max_cta_nivel = defaultdict(int)
    for (b, nv), n in cta_nivel.items():
        max_cta_nivel[nv] = max(max_cta_nivel[nv], n)
    grid = plano.grid
    larguras = sorted(por_nivel.values(), reverse=True)
    acima = {nv: n for nv, n in por_nivel.items() if n > grid}
    classe_nivel = Counter((classe_de[t], plano.nivel[t]) for t in plano.S)
    largura_classe = defaultdict(int)
    for (c, nv), n in classe_nivel.items():
        largura_classe[c] = max(largura_classe[c], n)
    acima_classe = Counter(classe_de[t] for t in plano.S if plano.nivel[t] in acima)
    # Bytes de peso por passo [E]: união das faixas por (passada, buffer) + experts MXFP4 por expert distinto.
    # Custo do modelo do 395 por classe [E] (µs somados; / grid = parcela por CTA).
    faixas, experts = [], 0.0
    d_target = EXPERTS_DISTINTOS[M]
    custo_classe = defaultdict(float)
    por_cta = BANDA_GBS * 1e3 / grid
    for t in plano.S:
        x = g.tarefas[t]
        b, fx = _bytes_peso_395(g, x, d_target)
        faixas += fx
        custo_classe[classe_de[t]] += CUSTO_FIXO_US + b / por_cta
    camadas_target = sum(1 for b in g.buffers if b.nome.startswith('model.layers.') and b.nome.endswith('experts.w13_weight'))
    experts += camadas_target * d_target * BYTES_EXPERT_MXFP4
    # MoE W4A16 (§9.moe): o compartilhado é o expert 512 dos bancos, lido em todo passo (distintos + 1).
    camadas_w4a16 = sum(1 for b in g.buffers if b.nome.startswith('model.layers.')
                        and b.nome.endswith('experts.w4a16.gate_weight'))
    experts += camadas_w4a16 * (d_target + 1) * BYTES_EXPERT_MXFP4
    passadas = sorted({x.nome.split('::')[1] for x in g.tarefas if x.nome.startswith('draft::p') and '.mlp.' in x.nome})
    experts_draft = len(passadas) * EXPERTS_DISTINTOS[1] * BYTES_EXPERT_DRAFT_INT8
    # Draft a16 (§9.moe-w8): o compartilhado é o expert 512 dos bancos W8A16, lido em toda passada (distintos + 1).
    passadas_a16 = {passada_draft(x.nome) for x in g.tarefas if x.nome.startswith('draft::d') and '.mlp.w8a16.' in x.nome}
    experts_draft_a16 = len(passadas_a16) * (EXPERTS_DISTINTOS[1] + 1) * BYTES_EXPERT_DRAFT_INT8
    uniao = _uniao_bytes(faixas)
    por_comp = defaultdict(float)
    for (passada, nome, *_), v in uniao.items():
        c = ('lm_head' if nome == 'lm_head.weight' else 'embedding' if 'embed_tokens' in nome else
             ('draft ' if passada else 'target ') + ('router BF16' if nome.endswith('mlp.gate.weight') else
                                                     'GDN' if 'linear_attn' in nome else 'QSA' if 'self_attn' in nome else
                                                     'HC' if 'hyper_connection' in nome else 'PLE' if '.ple.' in nome else
                                                     'shared' if 'shared_expert' in nome else 'fc' if 'mtp.' in nome
                                                     else 'outros'))
        por_comp[c] += v
    por_comp['target experts MXFP4 (distintos [E])'] += experts
    if experts_draft:
        por_comp['draft experts INT8 (10 por passada [E])'] += experts_draft
    if experts_draft_a16:
        por_comp['draft experts INT8 (10 + compartilhado por passada [E])'] += experts_draft_a16
    bytes_pesos = sum(por_comp.values())
    camadas_rec = sum(1 for b in g.buffers if b.nome.endswith('.rec.checkpoint'))
    estado_gdn = camadas_rec * meta['B'] * ESTADO_GDN_REC_BYTES[T]
    if camadas_rec:
        por_comp['target estado GDN ReplaySSM (§9.gdnrec [E])'] = estado_gdn
    bytes_passo = sum(por_comp.values())
    piso_ms = bytes_passo / (BANDA_GBS * 1e9) * 1e3
    # Memória dos buffers do programa por categoria (pesos ficam nos bancos do host; o nível quente do Engram à parte).
    por_categoria = defaultdict(int)
    nivel_quente = 0
    for b in g.buffers:
        if b.nome.endswith('.engram.nivel_quente'):
            nivel_quente += b.bytes
        else:
            por_categoria[b.categoria] += b.bytes
    return dict(
        alvo=meta['alvo'], forma=meta['forma'], B=meta['B'], T=T, M=M, modo=meta['modo'], grid=grid,
        tarefas=plano.n, buffers=len(g.buffers), tarefas_por_classe=dict(sorted(por_classe.items())),
        niveis=len(por_nivel), profundidade_caminho_critico=len(por_nivel),
        largura_maxima=larguras[0], largura_mediana=larguras[len(larguras) // 2],
        niveis_acima_do_grid=len(acima), tarefas_em_niveis_acima_do_grid=sum(acima.values()),
        largura_max_por_classe=dict(sorted(largura_classe.items())),
        carga_por_cta_ms_por_classe_E={c: round(v / grid / 1e3, 3) for c, v in
                                       sorted(custo_classe.items(), key=lambda x: -x[1])},
        carga_por_cta_ms_total_E=round(sum(custo_classe.values()) / grid / 1e3, 3),
        tarefas_em_niveis_acima_do_grid_por_classe=dict(acima_classe.most_common()),
        largura_por_nivel=[por_nivel[nv] for nv in sorted(por_nivel)],
        tarefas_por_cta_por_nivel_max=[max_cta_nivel[nv] for nv in sorted(por_nivel)],
        tarefas_por_cta_por_nivel_dist=dict(sorted(Counter(max_cta_nivel.values()).items())),
        lista_por_cta_max=max(len(x) for x in plano.listas), lista_por_cta_min=min(len(x) for x in plano.listas),
        contadores_leque=plano.contadores,
        bytes_peso_por_passo_E=round(bytes_pesos), bytes_estado_gdn_por_passo_E=round(estado_gdn),
        bytes_por_passo_E=round(bytes_passo), bytes_peso_por_componente_E={k: round(v) for k, v in
                                                                            sorted(por_comp.items())},
        piso_banda_ms_E=round(piso_ms, 3), piso_banda_so_pesos_ms_E=round(bytes_pesos / (BANDA_GBS * 1e6), 3),
        banda_modelo_GBs=BANDA_GBS, bytes_buffers_por_categoria=dict(sorted(por_categoria.items())),
        bytes_engram_nivel_quente=nivel_quente,
        estimado_heft_ms_E=round(plano.estimado_us / 1e3, 3) if plano.estimado_us else None,
        custo_fixo_us_M=CUSTO_FIXO_US, experts_distintos_E=d_target, opcoes=meta['opcoes'],
        **({'experts_distintos_criterio_E': 'limite superior min(512, 10*M), sem medição'} if M in (16, 32) else {}))


# Manifesto do host do gfx1151 (host_win/programa_mkg1.h do ramo HOST-SERVE): nome do buffer no programa -> nome do
# banco do plano de carga (host_win/leiaute_pesos.h). Pesos de camada: sufixo do gerador -> sufixo do banco, com o
# prefixo `Lii` da camada; globais: nome inteiro.
_PESOS_CAMADA_395 = {
    'linear_attn.in_proj_qkvzba.weight': 'gdn.in_proj.peso', 'linear_attn.in_proj_qkvzba.weight_scale': 'gdn.in_proj.escala',
    'linear_attn.out_proj.weight': 'gdn.out_proj.peso', 'linear_attn.out_proj.weight_scale': 'gdn.out_proj.escala',
    'linear_attn.conv1d.weight': 'gdn.conv_w', 'linear_attn.A_log': 'gdn.a_log', 'linear_attn.dt_bias': 'gdn.dt_bias',
    'linear_attn.norm.weight': 'gdn.norma',
    'self_attn.qkv_index_proj.weight': 'qsa.entrada.peso', 'self_attn.qkv_index_proj.weight_scale': 'qsa.entrada.escala',
    'self_attn.o_proj.weight': 'qsa.o_proj.peso', 'self_attn.o_proj.weight_scale': 'qsa.o_proj.escala',
    'self_attn.q_norm.weight': 'qsa.q_norm', 'self_attn.k_norm.weight': 'qsa.k_norm',
    'self_attn.indexer.q_norm.weight': 'qsa.iq_norm', 'self_attn.indexer.k_norm.weight': 'qsa.ik_norm',
    'self_attn.rotary_emb.frequencias': 'qsa.freq',  # banco_do_binding: Lii.qsa.freq -> global.rope_freq
    'mlp.gate.weight': 'moe.router', 'mlp.shared_expert_gate.weight': 'moe.shared_gate',
    'mlp.experts.w4a16.gate_weight': 'moe.gw', 'mlp.experts.w4a16.gate_scale': 'moe.gs',
    'mlp.experts.w4a16.up_weight': 'moe.uw', 'mlp.experts.w4a16.up_scale': 'moe.us',
    'mlp.experts.w4a16.down_weight': 'moe.dw', 'mlp.experts.w4a16.down_scale': 'moe.ds',
    'ple.key_proj.weight': 'ple.key_proj.peso', 'ple.key_proj.weight_scale': 'ple.key_proj.escala',
    'ple.value_proj.weight': 'ple.value_proj.peso', 'ple.value_proj.weight_scale': 'ple.value_proj.escala',
    'ple.norm_key.weight': 'ple.norm_key', 'ple.norm_query.weight': 'ple.norm_query',
    'ple.norm_conv.weight': 'ple.norm_conv', 'ple.conv1d.weight': 'ple.conv1d',
    'ple.layer_multipliers': 'ple.ple_embedding.layer_multipliers',
    'ple.ngram_heads_vocab_sizes': 'ple.ple_embedding.ngram_heads_vocab_sizes',
    'ple.ngram_heads_offsets': 'ple.ple_embedding.ngram_heads_offsets',
    'ple.ngram_embedding.weight': 'ple.ple_embedding.ngram_embedding',
    'ple.ngram_embedding.weight_scale': 'ple.ple_embedding.ngram_embedding.weight_scale'}
_PESOS_HC_395 = {'hc_norm.weight': 'norma_hc', 'input_mix_weight_down+block_inject.weight': 'hc_down.peso',
                 'input_mix_weight_down+block_inject.weight_scale': 'hc_down.escala',
                 'input_mix_weight_up.weight': 'hc_up.peso', 'input_mix_weight_up.weight_scale': 'hc_up.escala'}
_RAMOS_HC_395 = {'attn_hyper_connection': 'hc_attn', 'mlp_hyper_connection': 'hc_mlp'}
_PESOS_GLOBAIS_395 = {'model.embed_tokens.weight': 'global.embed_tokens.peso',
                      'model.embed_tokens.weight_scale': 'global.embed_tokens.escala',
                      'lm_head.weight': 'global.lm_head.peso', 'lm_head.weight_scale': 'global.lm_head.escala'}
# Buffers que o host escreve ou lê por nome no modo serve (nomes fixos do manifesto).
BUFFERS_FIXOS_395 = {
    'target.input_ids': 'global.token_entrada',  # I32 [M+1]: tokens do passo em [0, M); o elemento M fica sem uso no M1
    'model.layers.1.ple.input_ids': 'global.token_entrada.i64',  # I64 [M]: os mesmos tokens para o hash da PLE
    'target.greedy': 'global.argmax',  # I32 [M]: id vencedor da cabeça por linha
    'target.logits': 'global.logits',  # BF16 (serve) ou F32 (conferência) [M][VOCAB]
    'target.argmax.valores': 'global.argmax.valores', 'target.argmax.indices': 'global.argmax.indices',
    'target.argmax.nao_finito': 'global.argmax.nao_finito',  # I32 [M]: 0 finito, 1 NaN, 2 +inf, 3 -inf
    'target.qsa_w8a16.comprimentos': 'global.qsa.comprimentos',  # I32 [M]: posição do token novo (todas as QSA)
    'target.qsa_w8a16.tabela': 'global.qsa.tabela',  # I32 [páginas]: tabela de páginas (todas as QSA)
    # Engram do gather da PLE a16 (engram::preparar_passo do host, com a GPU parada; todos `entrada`):
    'model.layers.1.ple.engram.ids': 'global.engram.ids',  # I64 [M][16]: ids n-gram do host (= os do PLE_HASH)
    'model.layers.1.ple.engram.slots': 'global.engram.slots',  # I32 [M][16]: slot de cada id no nível quente
    'model.layers.1.ple.engram.nivel_quente': 'global.engram.nivel_quente',  # FP8 [S·160]: linhas residentes
    'model.layers.1.ple.engram.escala': 'global.engram.escala',  # F32 [1]: o BF16 da escala do checkpoint
    'model.layers.1.ple.engram.contexto': 'global.engram.contexto',  # I64 [B][2]: tokens anteriores (EOS 248044)
    'model.layers.1.ple.engram.inicios': 'global.engram.inicios'}  # I32 [B+1]: inícios das requisições (0, 1, ..)
_CATEGORIA_HOST = {'peso': 'peso', 'estado': 'estado', 'entrada': 'entrada', 'temporario': 'temporario',
                   'intermediario': 'temporario', 'saida': 'temporario'}
# Pesos do MTP do draft a16 (draft_mtp_a16_395) -> bancos `mtp.*` do plano de carga do host (host_win/leiaute_pesos.h:
# `mtp.layers.0.*` com o prefixo `mtp` nas tabelas da camada; o mixer final do MTP é `mtp.hc_final`). Experts W8A16:
# bancos INT8 [513][linhas][K] e escalas F32 [513][linhas] (`mtp.moe.<gate|up|down>.<peso|escala>`).
_PESOS_MOE_W8_395 = {'mlp.experts.w8a16.%s_%s' % (mat, s): 'moe.%s.%s' % (mat, 'peso' if s == 'weight' else 'escala')
                     for mat in ('gate', 'up', 'down') for s in ('weight', 'scale')}
_PESOS_PROLOGO_MTP_395 = {'mtp.pre_fc_norm_embedding.weight': 'mtp.pre_fc_norm_embedding',
                          'mtp.pre_fc_norm_hidden.weight': 'mtp.pre_fc_norm_hidden',
                          **{'mtp.%s.%s' % (fc, s): 'mtp.%s.%s' % (fc, 'peso' if s == 'weight' else 'escala')
                             for fc in ('fc_embedding', 'fc_hidden') for s in ('weight', 'weight_scale')}}
# Buffers fixos das passadas do draft a16 (`draft::dK::<sufixo>`): o argmax (id proposto, lido pelo host e pela
# EMBEDDING da passada seguinte) e o comprimento da QSA48 da passada (escrito pelo host: L + K - 1).
_FIXOS_PASSADA_DRAFT_395 = {'mtp.greedy': 'global.draft.%s', 'qsa_w8a16.comprimentos': 'global.draft.%s.qsa.comprimentos'}


def _nome_fixo_draft_a16(nome):
    """Nome fixo no manifesto de um buffer das passadas do draft a16, ou None.

    @param nome: nome do buffer no gerador
    @return: str (`global.draft.dK`, `global.draft.dK.qsa.comprimentos`) ou None
    """
    import re
    m = re.match(r'^draft::(d\d+)::(.*)$', nome)
    if m is None or m.group(2) not in _FIXOS_PASSADA_DRAFT_395:
        return None
    return _FIXOS_PASSADA_DRAFT_395[m.group(2)] % m.group(1)


def nome_manifesto_395(nome, categoria):
    """Nome de um buffer do programa do gfx1151 no manifesto do host.

    @param nome: nome do buffer no gerador
    @param categoria: categoria do buffer no gerador
    @return: str nome no manifesto (pesos: o banco do plano de carga do host ou um nome que `banco_do_binding` resolve)
    @throws ValueError: peso sem banco conhecido (draft MI300 por passada e pesos sem leiaute no host)
    @llmdoc Pesos: `model.layers.N.<sufixo>` -> `LNN.<banco>` (_PESOS_CAMADA_395; HC: `LNN.hc_attn|hc_mlp.<peça>`),
        mixer final `model.hyper_connection_mixer.*` -> `global.hc_final.*`, embedding e lm_head em `global.*`; MTP do
        draft a16: `mtp.layers.0.<sufixo>` -> `mtp.<banco>` (as mesmas tabelas e _PESOS_MOE_W8_395),
        `mtp.hyper_connection_mixer.*` -> `mtp.hc_final.*` e o prólogo por _PESOS_PROLOGO_MTP_395. Os buffers de
        BUFFERS_FIXOS_395 e os fixos das passadas do draft a16 (`global.draft.dK`, `global.draft.dK.qsa.comprimentos`)
        levam o nome fixo; o controle da GDN vira `LNN.gdn.controle` (o host acha os controles pelo sufixo
        `.controle`); o resto troca `model.layers.N.` por `LNN.`, `mtp.layers.0.` por `mtp.`, `model.` por `global.`
        e `draft::dK::` por `global.draft.dK.`.
    """
    import re
    if nome in BUFFERS_FIXOS_395:
        return BUFFERS_FIXOS_395[nome]
    fixo = _nome_fixo_draft_a16(nome)
    if fixo is not None:
        return fixo
    m = re.match(r'^model\.layers\.(\d+)\.(.*)$', nome)
    mtp = re.match(r'^mtp\.layers\.0\.(.*)$', nome)
    if categoria == 'peso':
        if nome in _PESOS_GLOBAIS_395:
            return _PESOS_GLOBAIS_395[nome]
        if nome in _PESOS_PROLOGO_MTP_395:
            return _PESOS_PROLOGO_MTP_395[nome]
        for mixer, banco in (('model.hyper_connection_mixer.', 'global.hc_final.'),
                             ('mtp.hyper_connection_mixer.', 'mtp.hc_final.')):
            if nome.startswith(mixer) and nome[len(mixer):] in _PESOS_HC_395:
                return banco + _PESOS_HC_395[nome[len(mixer):]]
        if m is not None or mtp is not None:
            pre, resto = ('L%02d' % int(m.group(1)), m.group(2)) if m is not None else ('mtp', mtp.group(1))
            if resto in _PESOS_CAMADA_395:
                return pre + '.' + _PESOS_CAMADA_395[resto]
            if mtp is not None and resto in _PESOS_MOE_W8_395:
                return pre + '.' + _PESOS_MOE_W8_395[resto]
            ramo, _, peca = resto.partition('.')
            if ramo in _RAMOS_HC_395 and peca in _PESOS_HC_395:
                return '%s.%s.%s' % (pre, _RAMOS_HC_395[ramo], _PESOS_HC_395[peca])
        raise ValueError('Peso sem banco no plano de carga do gfx1151: ' + nome)
    if m is not None:
        pre, resto = 'L%02d' % int(m.group(1)), m.group(2)
        if resto == 'linear_attn.rec.controle':
            return pre + '.gdn.controle'
        return pre + '.' + resto
    if mtp is not None:
        return 'mtp.' + mtp.group(1)
    passada = re.match(r'^draft::(d\d+)::(.*)$', nome)
    if passada is not None:
        return 'global.draft.%s.%s' % passada.groups()
    if nome.startswith('model.'):
        return 'global.' + nome[6:]
    return nome


def gravar_manifesto_395(g, caminho):
    """Manifesto TSV dos buffers do programa do gfx1151 no formato do host (id, nome, dtype, categoria, elementos).

    @param g: Grafo do gfx1151
    @param caminho: Path do TSV
    @return: dict com caminho, SHA-256 e a lista (nome no gerador, nome no manifesto) dos buffers fixos
    @throws ValueError: peso sem banco, nome repetido, com espaço/tabulação ou categoria fora do vocabulário do host
    @llmdoc Mesmo formato de runtime/emissor_w8a16_395.py::gravar_programa (lido por host_win/programa_mkg1.h::
        ler_manifesto): uma linha por buffer, ids 0..n-1 em ordem. Categorias do host: peso (banco do plano), estado,
        temporario e entrada (bancos próprios zerados na carga); `intermediario` e `saida` do gerador vão como
        `temporario` (o host lê o argmax e os logits pelo nome fixo).
    """
    linhas, vistos, fixos = [], set(), []
    for b in g.buffers:
        if b.categoria not in _CATEGORIA_HOST:
            raise ValueError('Categoria sem equivalente no host: %s (%s)' % (b.categoria, b.nome))
        n = nome_manifesto_395(b.nome, b.categoria)
        if any(ch in n for ch in ' \t\n') or n in vistos:
            raise ValueError('Nome de manifesto com espaço ou repetido: %r (%s)' % (n, b.nome))
        vistos.add(n)
        if b.nome in BUFFERS_FIXOS_395 or _nome_fixo_draft_a16(b.nome) is not None:
            fixos.append((b.nome, n))
        linhas.append('%d\t%s\t%s\t%s\t%d\n' % (b.id, n, b.dtype, _CATEGORIA_HOST[b.categoria], b.elementos))
    texto = ''.join(linhas).encode()
    caminho = Path(caminho)
    caminho.write_bytes(texto)
    return dict(manifesto=str(caminho), manifesto_sha256=hashlib.sha256(texto).hexdigest(), buffers_fixos=fixos)


def gravar(g, plano, destino, *, manifesto=False):
    """MKG1 e as tabelas do plano (npz) em `destino`, com o SHA-256 de cada.

    @param g: Grafo
    @param plano: Plano
    @param destino: prefixo do caminho (sem extensão), fora do repositório
    @param manifesto: True = grava também o manifesto do host do gfx1151 (`<destino>.tsv`, gravar_manifesto_395)
    @return: dict com caminhos, bytes e SHA-256 (mkg1, plano = cadeia_producao_serving_mi300.sha_plano, manifesto)
    @throws ValueError: manifesto recusado por gravar_manifesto_395
    """
    import io
    import numpy as np
    from grafo.abi import serializar
    from runtime.cadeia_producao_serving_mi300 import sha_plano, ARRAYS_PLANO
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    mkg1 = serializar(g)
    (destino.with_suffix('.mkg1')).write_bytes(mkg1)
    buf = io.BytesIO()
    np.savez(buf, **{k: np.ascontiguousarray(getattr(plano, k)) for k in ARRAYS_PLANO},
             contadores=np.array([plano.contadores], dtype=np.uint32))
    (destino.with_suffix('.npz')).write_bytes(buf.getvalue())
    nomes = '\n'.join(x.nome for x in g.tarefas).encode()
    r = dict(mkg1=str(destino.with_suffix('.mkg1')), mkg1_bytes=len(mkg1),
             mkg1_sha256=hashlib.sha256(mkg1).hexdigest(), plano_sha256=sha_plano(plano),
             nomes_sha256=hashlib.sha256(nomes).hexdigest(), npz=str(destino.with_suffix('.npz')))
    if manifesto:
        r.update(gravar_manifesto_395(g, destino.with_suffix('.tsv')))
    return r


def main(argv=None):
    """CLI: gera, planeja, confere, grava e imprime as estatísticas (JSON).

    @param argv: argumentos (None = sys.argv)
    @return: 0
    @throws ValueError: forma/alvo fora da tabela ou programa recusado na conferência
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--alvo', required=True, choices=('gfx942', 'gfx950', 'gfx1151'))
    p.add_argument('--forma', required=True, choices=sorted(FORMAS))
    p.add_argument('--saida', type=Path, required=True, help='diretório dos programas gerados (fora do repo)')
    p.add_argument('--json', type=Path, help='grava as estatísticas neste arquivo')
    p.add_argument('--conferencia', action='store_true',
                   help='logits F32 (modo de conferência do KLD; gfx1151, formas decode/prefill/verify-m4)')
    p.add_argument('--engram-slots', type=int, help='S do nível quente do Engram (gfx1151; padrão do emissor)')
    a = p.parse_args(argv)
    t0 = time.monotonic()
    g, meta = gerar_grafo(a.alvo, a.forma, conferencia=a.conferencia, engram_slots=a.engram_slots)
    t1 = time.monotonic()
    plano = planejar(g, a.alvo, meta['M'])
    t2 = time.monotonic()
    est = estatisticas(g, plano, meta)
    # Manifesto do host: programas do gfx1151 sem o draft MI300 por passada (decode M4 híbrido, sem banco no host); o
    # decode M1 com o draft a16 (bancos `mtp.*`) tem manifesto.
    manifesto = a.alvo == 'gfx1151' and (meta['modo'] != 'passo' or meta['T'] == 1)
    ident = gravar(g, plano, a.saida / ('%s-%s%s' % (a.alvo, a.forma, '-conferencia' if a.conferencia else '')),
                   manifesto=manifesto)
    est.update(identidade=ident, segundos=dict(grafo=round(t1 - t0, 1), plano=round(t2 - t1, 1)))
    texto = json.dumps(est, ensure_ascii=False, indent=1)
    if a.json:
        a.json.write_text(texto, encoding='utf8')
    print(texto)
    return 0


if __name__ == '__main__':
    sys.exit(main())
