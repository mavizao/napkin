"""R33: gerador ÚNICO do passo de decode na lista persistente composta.

Uma lista por passo: embedding (U6, CORPO60) → 48 camadas com HC (U2, CORPO 0..2), GDN
(U3, 3..12), PLE da camada 1 (U3b, 13..19), QSA (U4, 20..29) e MoE (U5, 40..50) → mixer
final (U2) → lm_head/argmax (U6, 61..63) → verificação MTP (64) → 3 passadas draft
(65..69 + HC/QSA/MoE do draft por passada). Todos os emissores são os das frentes
(gdn_composto_u3_mi300, qsa_composto_u4_mi300, moe_composto_u5_mi300,
saida_composta_u6_mi300, norma_hc_atom_mi300): este módulo só compõe os ganchos de
grafo_hc_48 (produtor_bloco, transformador_entrada, produtor_entrada, consumidor_final)
e a faixa de segmentos. Não muda forma, ordem nem parâmetros de nenhuma tarefa.

Os geradores por frente (grafo_camada_48 U3, grafo_camada_48_u4, grafo_camada_48_u5,
grafo_passo_u6) delegam para grafo_passo_composto com o subconjunto da sua etapa.

Admissão: uma lista, uma admissão HOST (admitir_composto, native/<alvo>/admissao_composta.h) com
despacho por faixa de CORPO (grafo/abi.py FAIXAS_CORPO = native/<alvo>/faixas_corpo.h).
Sem GPU/Torch: só descritores, contagens e auditoria. numerica_comprovada=False.

@package napkin.programas.gerador.runtime
@llmdoc PORTE-395: no gfx1151 o decode M1 pode levar as passadas do draft a16 encadeadas (passadas_draft_a16), com
    as ativações de cada passada pelo _ConstrutorPassada.
"""
from modelo.dimensoes_modelo import dimensao

_OCULTO, _CAMADAS, _HC_RAMOS = dimensao('OCULTO'), dimensao('CAMADAS'), dimensao('HC_RAMOS')

LIMITES_R33 = {
    'etapa': 'R33-passo-composto-unico',
    'inclui': ['HC U2 (0..2)', 'GDN U3 (3..12)', 'PLE U3b camada 1 (13..19)', 'QSA U4 (20..29; 30..39 recusados)',
               'MoE U5 (40..50)', 'saída/MTP U6 (60..69) com 3 passadas draft na mesma lista'],
    'fronteiras_externas': {
        'commit': 'write_pos/seq_lens/slot_mapping/num_accepted/replayssm_commit do ModelRunner Original '
                  '(dependem do aceite n-1 no host; fronteira antes da verificação n+1)',
        'qsa_draft_metadados': 'U4b (R34, qsa_draft_u4b=True): controles QSA do draft calculados na lista — '
                               'passada 0 reusa os controles do target e calcula positions=target+1 (CORPO30); '
                               'passadas k>=1 (CORPO31) portam _draft_decode_metadata lendo mtp.num_bonus do '
                               'CORPO64 (sem fronteira). Fora: requests reais (scheduled_bs, entrada I32 [1]); '
                               'os efeitos colaterais do ATOM nos buffers persistentes (context_lens, '
                               'slot_mapping, qsa_*) não são reproduzidos (o prepare_decode do passo n+1 os '
                               'regrava); kv_indices/plano flydsl não têm consumidor QSA. Com '
                               'qsa_draft_u4b=False os controles voltam a ser entradas readonly (2 lançamentos)',
        'sampler': 'somente greedy'},
    'reuso_arena': False, 'writer_unico_ativacoes': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}


class _ConstrutorPassada:
    """Construtor do caller com prefixo de passada draft nas ativações e nomes de tarefa.

    Pesos e estados (pools K/V do draft) ficam com o nome do owner, compartilhados entre
    as passadas; temporários/entradas recebem `draft::pK::` (writer único por passada). `instancia` (> 0 nas passadas
    do draft a16) vai nos grupos cooperativos marcados por este construtor: os grupos de cada passada que gravam o
    mesmo estado (KV do MTP) são instâncias distintas (grafo.descritores.MembroGrupo).
    """

    def __init__(self, c, prefixo, instancia=0):
        self._c, self._p, self._instancia = c, prefixo, instancia

    @property
    def tarefas(self):
        return self._c.tarefas

    @property
    def buffers(self):
        return self._c.buffers

    def buffer(self, nome, forma, dtype='f32', categoria='temporario', resolucao='direta', origem=''):
        if categoria not in ('peso', 'estado'):
            nome = self._p + nome
        return self._c.buffer(nome, forma, dtype, categoria, resolucao, origem)

    def tarefa(self, nome, opcode, acessos=(), dependencias=(), **atributos):
        return self._c.tarefa(self._p + nome, opcode, acessos=acessos, dependencias=dependencias, **atributos)

    def marcar_grupo_cooperativo(self, ids, itens, total):
        """Repassa a marcação do grupo cooperativo ao construtor do caller (ids globais).

        @param ids: ids das tarefas do grupo
        @param itens: (item_inicio, item_fim) de cada tarefa
        @param total: itens do grupo
        @return: None
        @throws ValueError: grupo recusado por Construtor.marcar_grupo_cooperativo
        @llmdoc Os emissores W4A16/W8A16 do gfx1151 (QSA CORPO 37, MoE) marcam os grupos pelo construtor que recebem;
            nas passadas do draft a16 esse construtor é este, com a instância da passada.
        """
        return self._c.marcar_grupo_cooperativo(ids, itens, total, instancia=self._instancia)


def grafo_passo_composto(*, requests, tokens_request, segmento=None, draft=True,
                         ple=True, ple_spec=None, ple_caps=None, camadas_gdn=None, ple_key_ordem_hipblaslt=False,
                         ple_engram_slots=None,
                         plano_qsa=None, camadas_qsa=None, draft_qsa=False, planos_qsa_draft=None,
                         moe=False, camadas_moe=None, moe_draft=True, tiles_por_tarefa=None, moe_r78=False, moe_agrupado=False,
                         moe_fusoes=False, moe_m4=False, moe_onda=False, moe_onda12=False, moe_reuso=False,
                         moe_conferencia=False, moe_equilibrio=False,
                         saida=False, passos_draft=None, produtor_bloco_draft=None, qsa_draft_u4b=True,
                         combine_inicial=True, mix_final=True, produtores=None, cabeca_target=None,
                         embedding_target=False, como_serving=False, logits_f32=False, passadas_draft_a16=0,
                         prefill_ultima_linha=False,
                         validar_estrutura=True, prova='passo-composto-r33', limites=None,
                         metadados=None, **plano_gdn):
    """Lista do passo composto.

    segmento: None (passo inteiro), s (fronteira HC s) ou (inicio, fim) (faixa contígua).
    plano_qsa: argumentos de plano_qsa_u4 sem requests/tokens_request (None: QSA externo).
    draft_qsa: sem `saida`, a atenção do draft U2 (M=B*T) com o plano target (U4).
    planos_qsa_draft: com `saida` e MTP, um plano QSA por passada draft (passada 0 M=B*T,
      demais M=B), cada um com os parâmetros vivos da passada; None mantém o attn do draft
      externo. moe/camadas_moe/moe_draft: U5 (draft por passada com `saida`).
    saida: U6 (embedding, lm_head/argmax, verificação MTP, draft por passada; draft U2 OFF).
    qsa_draft_u4b: com planos_qsa_draft, os controles QSA do draft são tarefas da lista (U4b, CORPO30/31)
      que leem mtp.num_bonus (passo inteiro = 1 lançamento); False mantém entradas readonly por passada.
    combine_inicial/mix_final: fronteiras parciais do grupo de child do encaixe serving
      (forward_composto_mi300.fronteiras_passo), com segmento=[s0..s1] (lista).
    produtores: {alias: ProdutorBloco} do encaixe serving (forward_composto_mi300); para esses
      aliases o bloco vem de produtor.emitir(c, alvo, mixed, buf, m) (pesos/estados reais
      vinculados pelo owner do encaixe) em vez do emissor padrão da etapa.
    cabeca_target (P2-HEAD-TARGET, sem `saida`): 'tiles', 'faixa' ou 'grade' (faixas de 320 colunas) acrescenta ao mixer final do target só a
      cabeça de produção (`u6.emitir_cabeca_target`: lm_head → argmax → greedy), sem embedding/verificação/draft;
      None = lista/SHA de antes.
    embedding_target (P3-CAMADA0, sem `saida`): o X0 do target vem do embedding U6 na própria lista (ids em
      `target.input_ids`), como no child do nível 5; False = lista/SHA de antes.
    logits_f32 (PORTE-395, com `saida` ou cabeca_target='p4'): logits do target em F32 para conferir o KLD
      no verify-m4 ou no prefill_ultima_linha; False = logits BF16 (serve).
    ple_engram_slots (PORTE-395, gfx1151): S do nível quente do Engram no gather da PLE a16 (None = o padrão do
      emissor, gdn_composto_u3_mi300.ENGRAM_SLOTS_PADRAO).
    passadas_draft_a16 (PORTE-395, gfx1151, com `saida` e B = T = 1): N passadas (1..3) do draft do MTP no regime a16
      (STUBS §9.draft) encadeadas depois do argmax do alvo, no mesmo programa; 0 = programa de antes.

    prefill_ultima_linha (PORTE-395): prefill B1/T16,32,64 com cabeca_target='p4', sem draft/saida/como_serving;
      lê somente o span da linha final do mixer na cabeça M1 (logits[1,V], greedy[1]). False preserva os demais caminhos.
    @llmdoc No gfx1151 o embedding do target é a forma INT8 de 4 acessos sobre o resíduo F32 (A2) e a cabeça a faixa
      P4 W8A16 (A3), as duas da STUBS §9.serve. O draft a16 sai de draft_mtp_a16_395 pelo consumidor do mixer final.
    """
    from runtime import gdn_composto_u3_mi300 as u3
    from runtime.norma_hc_atom_mi300 import grafo_hc_48
    pg = u3.plano_gdn_u3(requests=requests, tokens_request=tokens_request, **plano_gdn)
    if any(type(x) is not bool for x in (ple, draft, draft_qsa, moe, moe_draft, saida, validar_estrutura,
                                         qsa_draft_u4b, embedding_target, logits_f32, prefill_ultima_linha)):
        raise ValueError('Flags do passo composto exigem bool literal')
    if prefill_ultima_linha and (pg.get('alvo') != 'gfx1151' or requests != 1 or tokens_request not in (16, 32, 64)
                                  or cabeca_target != 'p4' or saida or draft or como_serving):
        raise ValueError('prefill_ultima_linha exige gfx1151 B1/T16,32,64, cabeça P4 e sem saída MTP/draft/como_serving')
    if logits_f32 and not (saida or cabeca_target == 'p4'):
        raise ValueError('logits_f32 exige saida=True (cabeça do passo U6) ou cabeca_target=\'p4\'')
    if type(passadas_draft_a16) is not int or not 0 <= passadas_draft_a16 <= 3:
        raise ValueError('passadas_draft_a16 exige int 0..3')
    if passadas_draft_a16 and (not saida or pg.get('alvo') != 'gfx1151' or requests != 1 or tokens_request != 1):
        raise ValueError('Draft a16 encadeado só no gfx1151, com saida=True e B = T = 1 (decode M1)')
    if type(como_serving) is not bool:
        raise ValueError('como_serving exige bool literal')
    # FRAMES-SERVING (diagnóstico): o ProdutorPLE do serving monta o plano PLE de um plano GDN sem `alvo`
    # (forward_composto_mi300: plano_ple_u3(plano_gdn_u3(requests, tokens_request, slots))), logo sem PLE-FUSAO; o
    # PACOTE-PLE sai pela geometria (pacote_ple ausente).
    # SERVING-PLANO: com o ProdutorPLE corrigido o serving monta o PLE do harness (PLE-FUSAO + PACOTE-PLE); a variante
    # como_serving fica só com a verificação MTP que o serving emite a mais.
    pg_ple = pg
    pp = (u3.plano_ple_u3(pg_ple, ple_spec=ple_spec, ple_caps=ple_caps, key_ordem_hipblaslt=ple_key_ordem_hipblaslt,
                          engram_slots=ple_engram_slots)
          if ple else None)  # R46: ordem hipBLASLt Original no key_proj (opt-in); PORTE-395: S do nível quente
    camadas_gdn = u3.CAMADAS_GDN if camadas_gdn is None else camadas_gdn
    if (type(camadas_gdn) not in (tuple, list) or len(set(camadas_gdn)) != len(camadas_gdn)
            or any(i not in u3.CAMADAS_GDN for i in camadas_gdn)):
        raise ValueError('Camadas GDN U3 devem ser lineares (não QSA) e únicas')
    gdn = set(camadas_gdn)
    # PORTE-395: o gfx1151 troca a fronteira dos blocos do target para F32 (HC W8A16 + QSA CORPO 37 + MoE W4A16).
    w8_395 = pg.get('alvo') == 'gfx1151'
    pq, qsa = None, set()
    if plano_qsa is not None:
        from runtime import qsa_composto_u4_mi300 as u4
        if type(plano_qsa) is not dict:
            raise ValueError('Plano QSA U4 dict')
        # PORTE-395: no gfx1151 a QSA do target é a cadeia W8A16 da §9.qsahc (CORPO 37); o plano U4 fica para os
        # controles do draft (U4b) e para as passadas do draft, que não têm forma no contrato.
        pq_u4 = u4.plano_qsa_u4(requests=requests, tokens_request=tokens_request, **plano_qsa)
        pq = (u4.plano_qsa_w8a16_395(requests=requests, tokens_request=tokens_request) if w8_395 else pq_u4)
        camadas_qsa = u4.CAMADAS_QSA if camadas_qsa is None else camadas_qsa
        if (type(camadas_qsa) not in (tuple, list) or len(set(camadas_qsa)) != len(camadas_qsa)
                or any(i not in u4.CAMADAS_QSA for i in camadas_qsa)):
            raise ValueError('Camadas QSA U4 devem ser full (3,7,...,47) e únicas')
        qsa = set(camadas_qsa)
    elif draft_qsa or planos_qsa_draft is not None:
        raise ValueError('QSA do draft exige plano_qsa (U4)')
    if draft_qsa and (saida or not draft):
        raise ValueError('draft_qsa (draft U2) exige draft=True e saida=False; com saida use planos_qsa_draft')
    mo = set()
    if moe:
        from runtime import moe_composto_u5_mi300 as u5
        camadas_moe = tuple(range(_CAMADAS)) if camadas_moe is None else camadas_moe
        if (type(camadas_moe) not in (tuple, list) or len(set(camadas_moe)) != len(camadas_moe)
                or any(type(i) is not int or not 0 <= i < _CAMADAS for i in camadas_moe)):
            raise ValueError('Camadas MoE U5 devem ser 0..47 únicas e moe_draft bool')
        mo = set(camadas_moe)
        pm_target = u5.plano_moe_w4a16_395(tokens=pg['M']) if w8_395 else u5.plano_moe_u5(tokens=pg['M'], tiles_por_tarefa=tiles_por_tarefa, r78=moe_r78,
                                    agrupado=moe_agrupado, fusoes=moe_fusoes, m4=moe_m4,
                                    **({'onda': True} if moe_onda else {}),
                                    **({'onda12': True} if moe_onda12 else {}),
                                    **({'reuso': moe_reuso} if moe_reuso else {}),
                                    **({'conferencia': True} if moe_conferencia else {}),
                                    **({'equilibrio': True} if moe_equilibrio else {}))  # R78: opt-ins do core --moe-u5-r78; PROF-MOE onda
    p6 = None
    if saida:
        from runtime import saida_composta_u6_mi300 as u6
        passos = tokens_request - 1 if passos_draft is None else passos_draft
        p6 = u6.plano_passo_u6(requests=requests, tokens_request=tokens_request, passos_draft=passos)
        if planos_qsa_draft is not None and (type(planos_qsa_draft) not in (tuple, list)
                                             or len(planos_qsa_draft) != p6['passos_draft']):
            raise ValueError('planos_qsa_draft exige um plano por passada draft')
    elif planos_qsa_draft is not None or passos_draft is not None:
        raise ValueError('Passadas draft por passada exigem saida=True (U6)')

    info = {'gdn': [], 'qsa': [], 'moe': [], 'ple': [], 'u4b': []}
    controles = {}

    def bloco_qsa(c, alvo, mixed, buf, m, plano, chave, nome_saida, *, draft_bloco):
        from runtime import qsa_composto_u4_mi300 as u4
        if plano['M'] != m:
            raise ValueError('Plano QSA com M diferente do módulo')
        if chave not in controles:
            # Um conjunto de controles vivos por modelo (target/draft) e, com U6, por passada.
            controles[chave] = u4.controles_qsa(c, alvo.modelo, plano)
        saida_b = buf(nome_saida, 'bloco.saida', (m, _OCULTO), 'intermediario')
        prefixo = alvo.alias.replace('attn_hyper_connection', 'self_attn')
        r = u4.emitir_camada_qsa(c, prefixo, mixed, saida_b, plano, controles[chave], draft=draft_bloco)
        r['camada'] = alvo.metadata()['camada_logica']
        r['modelo'] = chave
        info['qsa'].append(r)
        return r

    def bloco_moe(c, alvo, mixed, buf, m, nome_saida, plano, modelo):
        from runtime import moe_composto_u5_mi300 as u5
        saida_b = buf(nome_saida, 'bloco.saida', (m, _OCULTO), 'intermediario')
        r = u5.emitir_camada_moe(c, u5.prefixo_moe(alvo), mixed, saida_b, plano, modelo=alvo.modelo)  # INTEG17: classe 8
        r.update(camada=alvo.camada, modelo=modelo)
        info['moe'].append(r)
        return r

    if produtores is not None and (type(produtores) is not dict or any(
            not callable(getattr(p_, 'emitir', None)) for p_ in produtores.values())):
        raise ValueError('produtores exige {alias: ProdutorBloco com emitir}')

    def produtor(c, alvo, mixed, buf, m):
        if produtores is not None and alvo.alias in produtores:
            return produtores[alvo.alias].emitir(c, alvo, mixed, buf, m)
        if alvo.ramo == 'attn_hyper_connection':
            if alvo.modelo == 'target' and alvo.camada in gdn:
                saida_b = buf(alvo.alias, 'bloco.saida', (m, _OCULTO), 'intermediario')
                r = u3.emitir_camada_gdn(c, 'model.layers.%d.linear_attn' % alvo.camada, mixed, saida_b, pg)
                r['camada'] = alvo.camada
                info['gdn'].append(r)
                return r
            if (alvo.modelo == 'target' and alvo.camada in qsa) or (alvo.modelo == 'draft' and draft_qsa):
                return bloco_qsa(c, alvo, mixed, buf, m, pq, alvo.modelo, alvo.alias,
                                 draft_bloco=alvo.modelo == 'draft')
            return None
        if alvo.ramo == 'mlp_hyper_connection' and moe and (
                (alvo.modelo == 'target' and alvo.camada in mo) or (alvo.modelo == 'draft' and moe_draft)):
            return bloco_moe(c, alvo, mixed, buf, m, alvo.alias, pm_target, alvo.modelo)
        return None

    def produtor_draft(c, alvo, mixed, buf, m, *, passada, prefixo):
        """Blocos attn/mlp do draft na passada `passada` (U6): pesos/pools compartilhados."""
        from runtime import moe_composto_u5_mi300 as u5
        cp = _ConstrutorPassada(c, prefixo)
        nome = prefixo + alvo.alias
        if alvo.ramo == 'attn_hyper_connection' and planos_qsa_draft is not None:
            from runtime import qsa_composto_u4_mi300 as u4
            B, T = p6['B'], p6['T']
            kw = dict(planos_qsa_draft[passada])
            chave = 'draft::p%d' % passada
            if qsa_draft_u4b:
                # U4b: posições da passada contíguas [E, M] (index_select/+1 do EagleProposer).
                kw['posicoes_passo'] = B * T if passada == 0 else B
            plano = u4.plano_qsa_u4(requests=B, tokens_request=T if passada == 0 else 1, **kw)
            if qsa_draft_u4b and chave not in controles:
                controles[chave] = controles_draft_u4b(c, buf, plano, passada)
            return bloco_qsa(cp, alvo, mixed, buf, m, plano, chave, nome, draft_bloco=True)
        if alvo.ramo == 'mlp_hyper_connection' and moe and moe_draft:
            return bloco_moe(cp, alvo, mixed, buf, m, nome, u5.plano_moe_u5(tokens=m, draft=True, tiles_por_tarefa=tiles_por_tarefa, r78=moe_r78,
                                                            agrupado=moe_agrupado, fusoes=moe_fusoes, m4=moe_m4,
                                                            **({'onda': True} if moe_onda else {}),
                                                            **({'onda12': True} if moe_onda12 else {}),
                                                            **({'reuso': moe_reuso} if moe_reuso else {}),
                                                            **({'conferencia': True} if moe_conferencia else {}),
                                                            **({'equilibrio': True} if moe_equilibrio else {})),
                             'draft::p%d' % passada)
        return None

    def controles_draft_u4b(c, buf, plano, passada):
        """Controles QSA do draft da passada (U4b): passada 0 = target + posições+1 (CORPO30);
        k>=1 = _draft_decode_metadata a partir do aceite (mtp.num_bonus, CORPO31)."""
        from runtime import qsa_composto_u4_mi300 as u4
        T = p6['T']
        info['u4b'].append(passada)
        chave_alvo = 'target_u4' if w8_395 else 'target'  # gfx1151: controles U4 do target só para o draft
        if chave_alvo not in controles:
            controles[chave_alvo] = u4.controles_qsa(c, 'target', pq_u4)
        if passada == 0:
            return u4.controles_qsa_draft_p0(c, plano, controles[chave_alvo], T=T)
        anterior = controles.get('draft::p%d' % (passada - 1))
        if anterior is None:
            raise ValueError('U4b: passada %d sem os controles da passada anterior' % passada)
        nb = buf('mtp', 'num_bonus', (p6['B'],), 'saida', 'i32')
        return u4.controles_qsa_draft_passada(c, plano, passada=passada, ctl_anterior=anterior, num_bonus=nb,
                                              reais=u4.requisicoes_reais_qsa_draft(c), T=T)

    def transformador(c, alvo, x, buf, m):
        x2 = buf(alvo.alias, 'hyper_input.ple', (m, _HC_RAMOS * _OCULTO), 'intermediario')
        info['ple'].append(u3.emitir_ple_camada1(c, x, x2, pp))
        return x2

    estado6 = {}
    produtor_entrada = consumidor_final = None
    if cabeca_target is not None:
        if cabeca_target not in ('tiles', 'faixa', 'grade', 'p4') or saida or not mix_final:
            raise ValueError("cabeca_target exige 'tiles'/'faixa'/'grade'/'p4', saida=False e o mixer final")
        from runtime import saida_composta_u6_mi300 as u6c

        def consumidor_final(c, alvo, mixed, buf, m):
            if alvo.modelo != 'target':
                return None
            r = u6c.emitir_cabeca_target(c, buf, mixed, m=m, faixa=cabeca_target != 'tiles', grade=cabeca_target == 'grade',
                                         p4=cabeca_target == 'p4', prefill_ultima_linha=prefill_ultima_linha,
                                         logits_f32=logits_f32)
            estado6['cabeca_target'] = dict(head=len(r['head']), argmax=len(r['argmax']), faixa=cabeca_target != 'tiles',
                                            grade=cabeca_target == 'grade', **({'p4': True} if cabeca_target == 'p4' else {}),
                                             greedy=r['greedy'].id, logits=r['logits'].id)
            if como_serving:  # FRAMES-SERVING: a verificação MTP que o ProdutorSaida do serving emite depois da cabeça
                B, T = requests, tokens_request
                ids = buf('target', 'input_ids', (m + 1,), 'entrada', 'i32')
                u6c.emitir_verificacao(c, 'mtp.verificar', ids, r['greedy'], buf('mtp', 'tokens', (B, T), 'saida', 'i32'),
                                       buf('mtp', 'num_bonus', (B,), 'saida', 'i32'),
                                       buf('mtp', 'proximo_token', (B,), 'saida', 'i32'), requests=B, T=T)
                estado6['cabeca_target']['mtp_verificar'] = True
            return estado6['cabeca_target']
    if embedding_target and not saida:
        from runtime import saida_composta_u6_mi300 as u6

        def ids_target(buf, m):
            return buf('target', 'input_ids', (m + 1,), 'entrada', 'i32')

        def produtor_entrada(c, alvo, buf, m):
            if alvo.modelo != 'target':
                return False
            x0 = buf(alvo.alias, 'hyper_input', (m, _HC_RAMOS * _OCULTO), 'intermediario')
            estado6['embedding'] = u6.emitir_embedding(c, 'target.embedding', ids_target(buf, m), u6.lm_emb(buf), x0,
                                                       m=m, hc=_HC_RAMOS, escala=u6.escala_emb(buf))
            return True
    if saida:
        def ids_target(buf, m):
            # input_ids persistente [0:M+1] (o elemento M só é lido pelo shift do draft).
            return buf('target', 'input_ids', (m + 1,), 'entrada', 'i32')

        def produtor_entrada(c, alvo, buf, m):
            if alvo.modelo != 'target':
                return False
            x0 = buf(alvo.alias, 'hyper_input', (m, _HC_RAMOS * _OCULTO), 'intermediario')
            estado6['embedding'] = u6.emitir_embedding(c, 'target.embedding', ids_target(buf, m), u6.lm_emb(buf), x0,
                                                       m=m, hc=_HC_RAMOS, escala=u6.escala_emb(buf))
            return True

        def consumidor_final(c, alvo, mixed, buf, m):
            if alvo.modelo != 'target':
                return None
            x_final = buf(alvo.alias, 'hyper_input', (m, _HC_RAMOS * _OCULTO))
            pbd = produtor_bloco_draft
            if pbd is None and (moe or planos_qsa_draft is not None):
                pbd = produtor_draft
            r = u6.emitir_saida_target(c, buf, x_final, mixed, p6, ids=ids_target(buf, m), produtor_bloco_draft=pbd,
                                       logits_f32=logits_f32, passadas_draft_a16=passadas_draft_a16)
            estado6['saida'] = r
            return r

    from runtime.norma_hc_atom_mi300 import hc_w8a16_395_ativo
    with hc_w8a16_395_ativo(w8_395):  # PORTE-395: HC W8A16 nos módulos do target só no gfx1151
        g = grafo_hc_48(tokens=pg['M'], draft=draft and not saida, segmento=segmento, validar_estrutura=False,
                    produtor_bloco=produtor,
                    transformador_entrada=transformador if ple else None,
                    aliases_entrada=(u3.ALVO_PLE,) if ple else (),
                    produtor_entrada=produtor_entrada, consumidor_final=consumidor_final,
                    combine_inicial=combine_inicial, mix_final=mix_final,
                    metadados_extra=dict({'prova': prova, 'plano_gdn': pg, 'camadas_gdn': info['gdn'],
                                          'plano_ple': pp, 'ple': info['ple'], 'plano_qsa': pq,
                                          'camadas_qsa': info['qsa'], 'camadas_moe': info['moe'],
                                          'passadas_u4b': info['u4b'],
                                          'plano_moe': pm_target if moe else None, 'plano_u6': p6,
                                          'saida_u6': estado6, 'limites': limites or LIMITES_R33,
                                          'qsa_draft_u4b': bool(saida and planos_qsa_draft is not None
                                                                and qsa_draft_u4b),
                                          'limites_r33': LIMITES_R33,
                                          'captura': 'estatica (flags=0)'}, **(metadados or {})))
    if validar_estrutura:
        from grafo.validacao import validar
        validar(g)
    return g


def contar_por_faixa(graph):
    """Tarefas por faixa de CORPO (grafo/abi.py FAIXAS_CORPO), sem o FIM."""
    from grafo.abi import faixa_corpo
    from grafo.descritores import Opcode
    r = {}
    for t in graph.tarefas:
        if t.opcode == Opcode.FIM:
            continue
        f = faixa_corpo(t.parametros.get('CORPO', 0))
        r[f] = r.get(f, 0) + 1
    return r


def lancamentos_por_passo(ntarefas, *, limite=None):
    """Lançamentos persistentes do passo com o teto do parser (FIM incluído em ntarefas).

    1 se 0 < ntarefas < limite; senão a reserva particionar_passo (U3b) por faixa de segmentos.
    A fronteira entre passos é antes da verificação n+1 (o host precisa do aceite n, U6 §2.2).
    """
    from runtime.gdn_composto_u3_mi300 import LIMITE_TAREFAS_MAXIMO
    limite = LIMITE_TAREFAS_MAXIMO if limite is None else limite
    if type(ntarefas) is not int or ntarefas <= 0:
        raise ValueError('ntarefas inválido')
    return 1 if ntarefas < limite else None


FORMAS = tuple((b, t) for b in range(1, 9) for t in (1, 4))
# Frame de forma (sintético, não é recibo): o mesmo PQ dos testes U4 (20k de contexto,
# página16, MRoPE [3,passo]); posicoes_passo >= M é ajustado por forma.
PQ_FORMA = dict(paginas=64, colunas=1376, max_seq_len=22000, rope_posicoes=262144, rope_tabela='bf16',
                mrope_secoes=(11, 11, 10), mrope_interleaved=True, posicoes_eixos=3, posicoes_passo=64,
                kv_splits=64, block_n=64)


def plano_qsa_forma(m):
    return dict(PQ_FORMA, posicoes_passo=max(PQ_FORMA['posicoes_passo'], m))


def grafo_passo_forma(B, T, **kw):
    """Passo inteiro (todas as etapas) no frame de forma PQ_FORMA: B x T, MTP3 em T4."""
    planos_draft = None
    if T > 1:
        planos_draft = tuple(plano_qsa_forma(B * T if k == 0 else B) for k in range(T - 1))
    return grafo_passo_composto(requests=B, tokens_request=T, plano_qsa=plano_qsa_forma(B * T),
                                planos_qsa_draft=planos_draft, moe=True, saida=True, **kw)


def contagens_por_forma(formas=FORMAS, **kw):
    """Tarefas por forma do passo inteiro (gerado), por faixa, e lançamentos com o teto vigente."""
    from runtime.gdn_composto_u3_mi300 import LIMITE_TAREFAS_MAXIMO
    tabela = []
    for B, T in formas:
        g = grafo_passo_forma(B, T, validar_estrutura=False, **kw)
        n = len(g.tarefas)
        tabela.append({'B': B, 'T': T, 'M': B * T, 'tarefas': n, 'por_faixa': contar_por_faixa(g),
                       'buffers': len(g.buffers), 'limite': LIMITE_TAREFAS_MAXIMO,
                       'lancamentos': lancamentos_por_passo(n)})
    return tabela
