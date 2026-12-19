"""Passadas do draft do MTP no regime a16 do gfx1151 (PORTE-GFX1151-STUBS §9.draft), encadeadas depois do decode M1.

Responsabilidades:
- nomes dos pesos do MTP no programa (`mtp.*`, os do checkpoint, nos leiautes W8A16 do gfx1151) e dos buffers de cada
  passada (`draft::dK::`, K = 1..3: a passada que propõe o token d_K);
- `emitir_passadas_draft_a16`: por passada, com M = 1,
    EMBEDDING CORPO 60 INT8 com HC = 1 (id = argmax anterior) → NORMA CORPO 69 F32 (pre_fc_norm_embedding, 2560)
    → GEMM CORPO 68 F32 (fc_embedding) ‖ NORMA 69 F32 (pre_fc_norm_hidden, 10240) sobre h → GEMM 68 F32 com 4 linhas
    (fc_hidden) → SOMAR CORPO 66 F32 (X0) → camada 48: norma + down/inject + up do hc_attn (HC W8A16), QSA48 CORPO 37
    com ROPE_DESLOCAMENTO 1 e o KV próprio do MTP, combine + norma do hc_mlp, mix do hc_mlp, MoE W8A16 (§9.moe-w8),
    combine + norma do mtp.final_hc → final_hc (down 320 sem inject, up + mistura) → cabeça faixa P4 W8A16
    compartilhada (lm_head do alvo) → argmax I32 em `draft::dK::mtp.greedy`;
- encadeamento: o argmax da passada K é o id da EMBEDDING da passada K + 1 (o descritor lê o id na admissão, classe
  VIVA: a aresta argmax → embedding é a RAW direta que o Construtor infere pela leitura do buffer); o h da 1ª passada é
  o resíduo F32 do alvo que o combine da camada 47 grava (entrada do mixer final), e o das seguintes, o resíduo novo da
  camada 48 da passada anterior (o mesmo binding F32 [1][4][2560] que o combine + norma do final_hc grava).

@package napkin.programas.gerador.runtime
@llmdoc Só descritores (sem GPU nem Torch). Reaproveita os emissores do alvo (HC W8A16 de norma_hc_atom_mi300, QSA
    W8A16 de qsa_composto_u4_mi300, MoE de moe_composto_u5_mi300 e a saída U6); pesos e estados (KV do MTP, TRAB do
    MoE) ficam com o nome do dono e são compartilhados entre as passadas, os temporários levam o prefixo da passada
    (_ConstrutorPassada). A QSA do draft lê a tabela de páginas do alvo e um comprimento próprio por passada, escrito
    pelo host (L, L + 1, L + 2 para o token do alvo na posição L). Os grupos cooperativos de cada passada levam a
    instância K (os do PREPARAR gravam o KV compartilhado e os do ROTEADOR o TRAB compartilhado, em sequência).
"""
from modelo.dimensoes_modelo import dimensao

PASSADAS_DRAFT_A16 = 3
HIDDEN, RAMOS = dimensao('OCULTO'), dimensao('HC_RAMOS')
LARGURA = RAMOS * HIDDEN
PREFIXO_PASSADA = 'draft::d%d::'
CAMADA_MTP = 'mtp.layers.0'
# Módulos HC do MTP: (alias no programa, com inject). O mixer final do MTP é o `mtp.hyper_connection_mixer` do
# checkpoint (banco `mtp.hc_final.*` no host): hc_mix sem inject, down de 320 linhas.
HC_ATENCAO = CAMADA_MTP + '.attn_hyper_connection'
HC_MLP = CAMADA_MTP + '.mlp_hyper_connection'
HC_FINAL = 'mtp.hyper_connection_mixer'
# Nomes fixos dos buffers por passada que o host lê ou escreve (sufixo depois de `draft::dK::`).
GREEDY_PASSADA = 'mtp.greedy'
COMPRIMENTOS_PASSADA = 'qsa_w8a16.comprimentos'


def nome_passada(k, sufixo):
    """Nome de um buffer ou tarefa da passada k (0-based) do draft a16.

    @param k: índice da passada (0 = a que propõe d1)
    @param sufixo: nome sem o prefixo da passada
    @return: str `draft::d<k+1>::<sufixo>`
    """
    return PREFIXO_PASSADA % (k + 1) + sufixo


def _pesos_mtp(c):
    """Pesos do prólogo e dos três módulos HC do MTP no leiaute W8A16 do gfx1151.

    @param c: construtor do grafo (o do caller, sem prefixo: pesos compartilhados entre as passadas)
    @return: dict nome lógico -> Buffer
    @llmdoc Normas do prólogo BF16 (bancos BF16 do host), FC INT8 por canal em binding FP8 + escala F32; HC: norma F32,
        down|inject [324][10240] (final: [320][10240]) e up permutado [10240][320] INT8 + escalas F32, os nomes do
        HC W8A16 do alvo (norma_hc_atom_mi300._modulo_hc_w8a16_395).
    """
    w = {'pre_fc_norm_embedding': c.buffer('mtp.pre_fc_norm_embedding.weight', (HIDDEN,), 'bf16', 'peso'),
         'pre_fc_norm_hidden': c.buffer('mtp.pre_fc_norm_hidden.weight', (LARGURA,), 'bf16', 'peso')}
    for fc in ('fc_embedding', 'fc_hidden'):
        w[fc] = c.buffer('mtp.%s.weight' % fc, (HIDDEN, HIDDEN), 'fp8', 'peso')
        w[fc + '.escala'] = c.buffer('mtp.%s.weight_scale' % fc, (HIDDEN,), 'f32', 'peso')
    from runtime.norma_hc_atom_mi300 import HC395_LINHAS_DOWN
    for alias in (HC_ATENCAO, HC_MLP, HC_FINAL):
        n_down = HC395_LINHAS_DOWN + (0 if alias == HC_FINAL else RAMOS)
        w[alias] = {'norma': c.buffer(alias + '.hc_norm.weight', (LARGURA,), 'f32', 'peso'),
                    'down': c.buffer(alias + '.input_mix_weight_down+block_inject.weight', (n_down, LARGURA), 'fp8',
                                     'peso'),
                    's_down': c.buffer(alias + '.input_mix_weight_down+block_inject.weight_scale', (n_down,), 'f32',
                                       'peso'),
                    'up': c.buffer(alias + '.input_mix_weight_up.weight', (LARGURA, HC395_LINHAS_DOWN), 'fp8', 'peso'),
                    's_up': c.buffer(alias + '.input_mix_weight_up.weight_scale', (LARGURA,), 'f32', 'peso')}
    return w


def _mix_hc(cp, alias, pesos, normado, *, inject):
    """Down(+inject) e up + mistura de um módulo HC W8A16 do MTP numa passada.

    @param cp: construtor da passada
    @param alias: alias do módulo HC
    @param pesos: dict do módulo em _pesos_mtp
    @param normado: normado BF16 [1][10240]
    @param inject: True = módulo com inject (logits F32 [1][4])
    @return: (misturado BF16 [1][2560], inject F32 [1][4] ou None)
    """
    from runtime.norma_hc_atom_mi300 import HC395_LINHAS_DOWN, emitir_mix_hc_w8a16_395
    silu = cp.buffer(alias + '.scaled_silu.saida', (1, HC395_LINHAS_DOWN), 'bf16', 'intermediario')
    raw = cp.buffer(alias + '.block_inject.raw', (1, RAMOS), 'f32', 'intermediario') if inject else None
    mixed = cp.buffer(alias + '.mix.saida', (1, HIDDEN), 'bf16', 'intermediario')
    emitir_mix_hc_w8a16_395(cp, alias, normado, pesos['down'], pesos['s_down'], silu, raw, pesos['up'], pesos['s_up'],
                            mixed, tokens=1)
    return mixed, raw


def emitir_passadas_draft_a16(c, buf, h_alvo, ids_alvo, *, passadas=PASSADAS_DRAFT_A16):
    """Passadas do draft do MTP a16 encadeadas depois do argmax do decode M1 do alvo (STUBS §9.draft).

    @param c: construtor do grafo
    @param buf: buf do frame do passo (alias, nome, forma, categoria, dtype): embed_tokens e lm_head do alvo
    @param h_alvo: resíduo F32 [1][10240] do alvo (combine da camada 47, entrada do mixer final)
    @param ids_alvo: argmax I32 [1] do alvo (id da EMBEDDING da 1ª passada)
    @param passadas: 1..3
    @return: dict com 'passadas' (por passada: ids, h, x0, comprimentos, faixa de tarefas, QSA e MoE) e os planos
    @throws ValueError: passadas fora de 1..3, h/ids fora da forma ou contrato de um emissor divergente
    @llmdoc A QSA48 usa o plano W8A16 M = 1 do alvo com rope_deslocamento 1 e controles próprios: a tabela de páginas
        do alvo (`target.qsa_w8a16.tabela`, o KV do MTP tem o mesmo leiaute de páginas) e o comprimento da passada
        (`draft::dK::qsa_w8a16.comprimentos`, entrada do host). O MoE é o W8A16 M = 1 (P 80, q 256, TAMANHO 1, a
        partição da prova da MOE-W8).
    """
    from runtime import saida_composta_u6_mi300 as u6
    from runtime.moe_composto_u5_mi300 import _emitir_camada_moe_w4a16_395, plano_moe_w8a16_395
    from runtime.norma_hc_atom_mi300 import emitir_combine_norma_hc_w8a16_395, emitir_norma_hc_w8a16_395
    from runtime.passo_composto_r33_mi300 import _ConstrutorPassada
    from runtime.qsa_composto_u4_mi300 import (_emitir_camada_qsa_w8a16_395, controles_qsa_w8a16_395,
                                               plano_qsa_w8a16_395)
    if type(passadas) is not int or not 1 <= passadas <= PASSADAS_DRAFT_A16:
        raise ValueError('Draft a16: passadas 1..%d' % PASSADAS_DRAFT_A16)
    if (h_alvo.dtype != 'f32' or h_alvo.elementos != LARGURA or h_alvo.categoria in ('peso', 'entrada')
            or ids_alvo.dtype != 'i32' or ids_alvo.elementos != 1):
        raise ValueError('Draft a16: h do alvo F32 [1][10240] escrito no programa e argmax I32 [1]')
    w = _pesos_mtp(c)
    lm, lm_escala = u6.lm_head_pesos(buf)
    emb_peso, emb_escala = u6.lm_emb(buf), u6.escala_emb(buf)
    if lm_escala is None or emb_escala is None:
        raise ValueError('Draft a16: cabeça e embedding W8A16/INT8 do gfx1151')
    pq = plano_qsa_w8a16_395(requests=1, tokens_request=1, rope_deslocamento=1)
    pm = plano_moe_w8a16_395(tokens=1)
    tabela = controles_qsa_w8a16_395(c, 'target', pq)['tabela']
    ids, h, out = ids_alvo, h_alvo, []
    for k in range(passadas):
        cp = _ConstrutorPassada(c, PREFIXO_PASSADA % (k + 1), instancia=k + 1)
        t0 = len(c.tarefas)
        f32 = lambda nome, forma: cp.buffer(nome, forma, 'f32', 'intermediario')  # noqa: E731
        bf16 = lambda nome, forma: cp.buffer(nome, forma, 'bf16', 'intermediario')  # noqa: E731
        # Prólogo (§9.draft, etapas 1 a 4).
        emb = f32('mtp.embedding', (1, HIDDEN))
        u6.emitir_embedding(cp, 'mtp.embedding', ids, emb_peso, emb, m=1, hc=1, escala=emb_escala)
        embn = bf16('mtp.pre_fc_norm_embedding.saida', (1, HIDDEN))
        u6.emitir_norma_draft(cp, 'mtp.pre_fc_norm_embedding', emb, w['pre_fc_norm_embedding'], embn, linhas=1,
                              largura=HIDDEN)
        fce = f32('mtp.fc_embedding.saida', (1, HIDDEN))
        u6.emitir_fc_draft_w8a16(cp, 'mtp.fc_embedding', embn, w['fc_embedding'], w['fc_embedding.escala'], fce,
                                 linhas=1)
        hidn = bf16('mtp.pre_fc_norm_hidden.saida', (1, LARGURA))
        u6.emitir_norma_draft(cp, 'mtp.pre_fc_norm_hidden', h, w['pre_fc_norm_hidden'], hidn, linhas=1,
                              largura=LARGURA)
        fch = f32('mtp.fc_hidden.saida', (RAMOS, HIDDEN))
        u6.emitir_fc_draft_w8a16(cp, 'mtp.fc_hidden', hidn, w['fc_hidden'], w['fc_hidden.escala'], fch, linhas=RAMOS)
        x0 = f32(HC_ATENCAO + '.hyper_input', (1, LARGURA))
        u6.emitir_fusao(cp, 'mtp.fundir', fch, fce, x0, linhas=1)
        # Camada 48 (§9.draft, etapa 5): hc_attn -> QSA48 -> combine + norma -> hc_mlp -> MoE W8A16.
        normado = bf16(HC_ATENCAO + '.hc_norm.saida', (1, LARGURA))
        emitir_norma_hc_w8a16_395(cp, HC_ATENCAO + '.hc_norm', x0, w[HC_ATENCAO]['norma'], normado, tokens=1)
        mixed, raw = _mix_hc(cp, HC_ATENCAO, w[HC_ATENCAO], normado, inject=True)
        comprimentos = cp.buffer(COMPRIMENTOS_PASSADA, (1,), 'i32', 'entrada')
        bloco = f32(HC_ATENCAO + '.bloco.saida', (1, HIDDEN))
        qsa = _emitir_camada_qsa_w8a16_395(cp, CAMADA_MTP + '.self_attn', mixed, bloco, pq,
                                           {'comprimentos': comprimentos, 'tabela': tabela})
        x1 = f32(HC_MLP + '.hyper_input', (1, LARGURA))
        normado = bf16(HC_MLP + '.hc_norm.saida', (1, LARGURA))
        emitir_combine_norma_hc_w8a16_395(cp, HC_ATENCAO + '.combine_inject+' + HC_MLP + '.hc_norm', x0, bloco, raw,
                                          x1, w[HC_MLP]['norma'], normado, tokens=1)
        mixed, raw = _mix_hc(cp, HC_MLP, w[HC_MLP], normado, inject=True)
        bloco = f32(HC_MLP + '.bloco.saida', (1, HIDDEN))
        moe = _emitir_camada_moe_w4a16_395(cp, CAMADA_MTP + '.mlp', mixed, bloco, pm)
        # Resíduo novo da camada 48 (h da passada seguinte) + norma do mtp.final_hc (§9.draft, etapa 6).
        x2 = f32(HC_FINAL + '.hyper_input', (1, LARGURA))
        normado = bf16(HC_FINAL + '.hc_norm.saida', (1, LARGURA))
        emitir_combine_norma_hc_w8a16_395(cp, HC_MLP + '.combine_inject+' + HC_FINAL + '.hc_norm', x1, bloco, raw, x2,
                                          w[HC_FINAL]['norma'], normado, tokens=1)
        mixed, _ = _mix_hc(cp, HC_FINAL, w[HC_FINAL], normado, inject=False)
        logits = bf16('mtp.logits', (1, u6.VOCAB))
        greedy = cp.buffer(GREEDY_PASSADA, (1,), 'i32', 'saida')
        u6.emitir_head_faixa(cp, 'mtp.lm_head', mixed, lm, logits, greedy, m=1,
                             buf=lambda n, f, d: cp.buffer('mtp.' + n, f, d, 'intermediario'), largura=u6.FAIXA_P4,
                             escala=lm_escala)
        out.append({'passada': k + 1, 'ids_lidos': ids.id, 'ids': greedy.id, 'h': h.id, 'x0': x0.id,
                    'residuo_camada48': x2.id, 'comprimentos': comprimentos.id, 'tarefas': [t0, len(c.tarefas) - 1],
                    'qsa': qsa['por_etapa'], 'moe': moe['por_classe']})
        ids, h = greedy, x2
    return {'passadas': out, 'plano_qsa': pq, 'plano_moe': pm}
