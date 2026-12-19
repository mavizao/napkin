"""U6: entrada, saída do target e controle MTP greedy na lista persistente (CORPO 60..69).

Fecha as pontas do forward de decode na mesma lista do U2+U3:
  ids (entrada I32) → EMBEDDING+repeat HC (CORPO60) → X0 do primeiro mix HC
  ... 48 camadas (HC U2, GDN U3, QSA U4, MoE U5) ...
  mixer final HC (já no U2; é a "norma final" do Qwen4Exp) → lm_head BF16 (CORPO61)
  → ARGMAX_PARCIAL tile 256 (CORPO62) → ARGMAX (CORPO63) → greedy I32
  → [MTP3] verificação greedy (CORPO64): aceites 1..T, token bônus, próximo token
  → [draft, 2ª fase] seleção do hidden HC na última posição aceita (CORPO65),
    embedding/normas/FC do draft, fusão (CORPO66), camada MTP, mixer final, lm_head, argmax.

Cada tarefa leva CORPO explícito (grafo/abi.py CORPO_*); o device recusa corpo sem
contrato (DESCRITOR_INVALIDO) e o HOST admite pelo hook U6 em admitir_u3_composto
(native/<alvo>/saida_composta_host.h). Sem GPU/Torch: só descritores, contagens e auditoria.
O commit de write_pos/seq_lens/slots continua do ModelRunner Original (a lista publica
aceites/tokens; não avança cursores) — ver LIMITES_U6['commit'].
PORTE-395 (gfx1151): cabeça faixa P4 W8A16, embedding INT8 por linha, FC do MTP W8A16 (CORPO 68, emitir_fc_draft_w8a16)
e, no decode M1, as passadas do draft a16 encadeadas depois do argmax (draft_mtp_a16_395).

@package napkin.programas.gerador.runtime
@llmdoc Gerador da entrada, da saída do target e do controle MTP (CORPOS 60..69) na lista de tarefas do child;
    os programas dos alvos CDNA não mudam com as formas do gfx1151.
"""
from runtime.alvo_gpu import ALVOS, resolver_alvo
from grafo.abi import (CORPO_ARGMAX_PARCIAL_U6, CORPO_ARGMAX_U6, CORPO_EMBEDDING_U6, CORPO_FC_DRAFT_U6,
                       CORPO_FUNDIR_DRAFT_U6, CORPO_HEAD_U6, CORPO_IDS_DRAFT_U6, CORPO_NORMA_DRAFT_U6,
                       CORPO_SELECIONAR_HIDDEN_U6, CORPO_VERIFICAR_MTP_U6)
from modelo.dimensoes_modelo import dimensao

VOCAB, HIDDEN, HC = dimensao('VOCABULARIO'), dimensao('OCULTO'), dimensao('HC_RAMOS')
TILE_ARGMAX = 256
PARTES_ARGMAX = (VOCAB + TILE_ARGMAX - 1) // TILE_ARGMAX
TOKENS_U6 = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32)
CORPOS_U6 = range(60, 70)

LIMITES_U6 = {
    'etapa': 'U6-entrada-saida-mtp-lista-unica',
    'inclui': ['EMBEDDING+repeat HC4 BF16 (CORPO60, cópia de bits) no X0 target',
               'mixer final HC (U2) = norma final do Qwen4Exp (não há RMSNorm final separada)',
               'lm_head BF16 248320x2560 com as cadeias do HEAD aprovado (LSU2/odd/pack8) e publicação '
               'BF16 RNE (CORPO61)', 'ARGMAX_PARCIAL tile256 + ARGMAX (CORPO62/63) na ordem do topk_select AITER '
               '(ord_signed_f32: NaN > +inf, -0 == +0, desempate menor id), sem abortar; diagnóstico '
               'não-finito por linha só como contador (D-R32-1)',
               'verificação MTP greedy por request (CORPO64): aceites, bônus, próximo token, PAD',
               'draft FIRST: seleção do hidden HC na última posição aceita (CORPO65), embedding HC1, '
               'normas grouped/FC/fusão (CORPO66), camada MTP, mixer final, lm_head/argmax compartilhados'],
    'fronteiras_externas': {
        'PLE': 'camada 1 — frente U3b (CORPO 13–19)', 'QSA': 'U4 (CORPO 20–39)', 'MoE': 'U5 (CORPO 40–59)',
        'draft_MID': 'passos 2 e 3 do draft (M=B) dependem do argmax do passo anterior do draft: '
                     'mesma fase 2 da lista (encadeados) ou lista própria — decisão em docs/entregas/'
                     'UNIFICACAO-U6-SAIDA-MTP-R32.md §5',
        'commit': 'write_pos/seq_lens/slot_mapping/aceites no host (ModelRunner Original). A lista lê os '
                  'cursores como entrada readonly e publica aceites/tokens; rollback continua Original',
        'sampler': 'somente greedy (temperature=0, sem top-k/p, sem min_tokens/EOS); outras políticas '
                   'ficam com o Sampler Original fora da lista'},
    'formas': 'B1-8 x T1/T4 (M=B*T em TOKENS_HC_U2), vocab 248320, hidden 2560, HC4',
    'reuso_arena': False, 'writer_unico_ativacoes': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}


def tarefas_saida_por_forward(m, *, mtp=False):
    """Contagem estática por forward (sem FIM)."""
    if type(m) is not int or m not in TOKENS_U6 or type(mtp) is not bool:
        raise ValueError('Saída U6 admite M em TOKENS_HC_U2 e mtp bool')
    r = {'EMBEDDING': m, 'HEAD': VOCAB // 16, 'ARGMAX_PARCIAL': PARTES_ARGMAX, 'ARGMAX': 1}
    if mtp:
        r['VERIFICAR'] = 1
    r['total'] = sum(r.values())
    return r


def emitir_embedding(c, nome, ids, peso, saida, *, m, hc, deslocamento=0, escala=None):
    """Uma tarefa por linha; ids I32/I64 entrada ou intermediário; peso readonly.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param ids: ids dos tokens
    @param peso: tabela de embedding [VOCAB][HIDDEN] (BF16; INT8 por linha em binding FP8 com `escala`)
    @param saida: X0 [m][hc·HIDDEN] (BF16; F32 no resíduo do HC W8A16 do gfx1151)
    @param m: linhas
    @param hc: ramos (1 ou HC)
    @param deslocamento: primeiro id lido
    @param escala: None = forma de 3 acessos (peso BF16); escala F32 [VOCAB] = forma INT8 por linha de 4 acessos
    @return: list de ids das tarefas
    @throws ValueError: contrato divergente
    @llmdoc PORTE-395 (item A2, STUBS §9.serve): com `escala` a tarefa tem 4 acessos (id, peso INT8 [V][H] inteiro,
        escala F32 [V] inteira, saída) e o corpo grava BF16 RNE(q·s) em FP32 nos `hc` ramos; o core aceita só a saída
        F32 (resíduo HC [M][HC][H] do target). A saída BF16 com `escala` (embedding do draft, hc 1, nas formas com MTP)
        é aceita aqui e ainda não tem forma no core.
    """
    from grafo.descritores import Acesso, Modo, Opcode
    dtypes_saida = ('bf16', 'f32') if _ALVO_P4 == 'gfx1151' and (hc == HC or escala is not None) else ('bf16',)
    if escala is None:
        peso_ok = peso.dtype == 'bf16'
    else:
        peso_ok = (peso.dtype == 'fp8' and escala.forma == (VOCAB,) and escala.dtype == 'f32'
                   and escala.categoria == 'peso')
    if (ids.elementos < deslocamento + m or ids.dtype not in ('i32', 'i64') or peso.forma != (VOCAB, HIDDEN)
            or not peso_ok or peso.categoria != 'peso' or saida.elementos != m * hc * HIDDEN
            or saida.dtype not in dtypes_saida or saida.categoria in ('peso', 'entrada') or hc not in (1, HC)):
        raise ValueError('Contrato embedding U6 divergente: ' + nome)
    meio = (Acesso(peso.id, Modo.LER, 0, VOCAB * HIDDEN),)
    if escala is not None:
        meio += (Acesso(escala.id, Modo.LER, 0, VOCAB),)
    return [c.tarefa('%s.r%d' % (nome, r), Opcode.EMBEDDING, requisicao=r, quantidade=hc * HIDDEN,
                     acessos=(Acesso(ids.id, Modo.LER, deslocamento + r, 1),) + meio
                     + (Acesso(saida.id, Modo.GRAVAR, r * hc * HIDDEN, hc * HIDDEN),),
                     parametros={'M': m, 'HIDDEN': HIDDEN, 'HC': hc, 'VOCAB': VOCAB,
                                 'CORPO': CORPO_EMBEDDING_U6}).id for r in range(m)]


def emitir_head(c, nome, x, peso, logits, *, m):
    """Tiles de 16 colunas cobrindo as M linhas (estrutura do grafo_saida aprovado)."""
    from grafo.descritores import Acesso, Modo, Opcode
    if (m not in TOKENS_U6 or x.forma != (m, HIDDEN) or x.dtype != 'bf16' or peso.forma != (VOCAB, HIDDEN)
            or peso.dtype != 'bf16' or peso.categoria != 'peso' or logits.forma != (m, VOCAB)
            or logits.dtype != 'bf16' or logits.categoria in ('peso', 'entrada')):
        raise ValueError('Contrato lm_head U6 divergente: ' + nome)
    ids = []
    for col in range(0, VOCAB, 16):
        acessos = (Acesso(x.id, Modo.LER, 0, m * HIDDEN), Acesso(peso.id, Modo.LER, col * HIDDEN, 16 * HIDDEN))
        acessos += tuple(Acesso(logits.id, Modo.GRAVAR, r * VOCAB + col, 16) for r in range(m))
        ids.append(c.tarefa('%s.tile.%d' % (nome, col // 16), Opcode.GEMM, inicio=col, quantidade=16,
                            acessos=acessos, parametros={'M': m, 'N': VOCAB, 'K': HIDDEN,
                                                         'CORPO': CORPO_HEAD_U6}).id)
    return ids


TOKENS_HEAD_FAIXA = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16)  # cadeia LSU2 (um bloco de 16 linhas)
# P2-HEAD-TARGET: faixas casadas com o grid operacional de 912 CTAs,
# 776 de 320 colunas (20 subtiles, 5 pares por wave) numa rodada, em vez de 970 de 256 em duas.
FAIXA_GRADE = 320
LARGURAS_FAIXA = (TILE_ARGMAX, FAIXA_GRADE)
# P4-CABECA-DRAFT: 3880 unidades de 64 colunas no grid base do alvo.
# gfx942: 608 faixas (232 x 448 + 376 x 384); gfx950: 512 faixas (296 x 512 + 216 x 448).
# gfx1151 (PORTE-395 F4, native/gfx1151/faixas_p4.h): 320 faixas = grid base 40 x MK_P4_FAIXAS_POR_CTA 8
# (40 x 832 + 280 x 768): a escala e a cota da faixa larga (6.912 B) cabem na FOLHA de 7.320 B; com 40 seriam 50.432 B.
FAIXA_P4 = 'p4-608'  # identificador histórico da opção; não codifica a dimensão física
P4_FAIXAS_POR_CTA = {'gfx1151': 8}  # espelho de MK_P4_FAIXAS_POR_CTA (alvos ausentes: 1 faixa por CTA do grid base)
_ALVO_P4 = resolver_alvo().gfx
P4_PARTES = ALVOS[_ALVO_P4].grid_padrao * P4_FAIXAS_POR_CTA.get(_ALVO_P4, 1)  # igual ao U6_P4_PARTES do binário
P4_Q, P4_LARGAS = divmod(VOCAB // 64, P4_PARTES)
P4_ESTREITA, P4_LARGA = 64 * P4_Q, 64 * (P4_Q + 1)
# Layouts P4 compilados (PARTES, largas, larga, estreita) por alvo.
LAYOUTS_P4 = ((608, 232, 448, 384), (512, 296, 512, 448), (320, 40, 832, 768))


def _conferir_grid_p4():
    """O binário tem PARTES por arquitetura; topologia KFD parcial não é novo layout compilado.

    @return: None
    @throws ValueError: alvo, CUs ou grid base diferentes dos do layout P4 importado
    @llmdoc PARTES = grid base x P4_FAIXAS_POR_CTA do alvo (8 no gfx1151, 1 nos CDNA).
    """
    a = resolver_alvo()
    if (a.gfx != _ALVO_P4 or a.cus != ALVOS[a.gfx].cus
            or a.grid_padrao * P4_FAIXAS_POR_CTA.get(a.gfx, 1) != P4_PARTES):
        raise ValueError('P4 exige CUs completos do alvo e grid igual ao binário Native (%d)' % P4_PARTES)


def faixas_p4():
    """Faixas P4 contíguas do grid base do alvo, largas primeiro (espelho de u6_p4_faixa)."""
    _conferir_grid_p4()
    out, col = [], 0
    for i in range(P4_PARTES):
        w = P4_LARGA if i < P4_LARGAS else P4_ESTREITA
        out.append((col, w))
        col += w
    if col != VOCAB or (P4_PARTES, P4_LARGAS, P4_LARGA, P4_ESTREITA) not in LAYOUTS_P4:
        raise ValueError('Layout P4 da cabeça divergente do grid base do alvo')
    return out


# DRAFT-NUM: PARTES faixas cobrindo [0, V) e as 384 colunas especiais finais; unidades de 64 colunas
# virtuais repartidas como no P4 (largas primeiro), sem atravessar o salto. Em gfx950, V=98304 produz
# 6 faixas de 256 e 506 de 192: PARTES explícito distingue as seis da faixa normal de 256/970.
# O marcador não é emitido em gfx942 (layout/ABI da lista histórica preservados).
VR_ESPECIAIS = VOCAB - 384


def faixas_vr(v):
    """Faixas virtuais do draft em [0, v) + [VR_ESPECIAIS, VOCAB), por grid base."""
    _conferir_grid_p4()
    if type(v) is not int or v <= 0 or v % 64 or v > VR_ESPECIAIS:
        raise ValueError('Vocabulário reduzido do draft exige V int múltiplo de 64 em (0, %d]' % VR_ESPECIAIS)
    unid = v // 64 + (VOCAB - VR_ESPECIAIS) // 64
    q, r = divmod(unid, P4_PARTES)
    larga, estreita = 64 * (q + 1), 64 * q
    if q < 1 or {larga, estreita} & {16, P4_LARGA, P4_ESTREITA} or (
            P4_PARTES != 512 and TILE_ARGMAX in (larga, estreita)):
        raise ValueError('Vocabulário reduzido do draft: larguras %d/%d colidem com as do target/P4' % (larga, estreita))
    out, vc = [], 0
    for i in range(P4_PARTES):
        w = larga if i < r else estreita
        if vc < v < vc + w:
            raise ValueError('Vocabulário reduzido do draft: faixa atravessa o salto V -> especiais')
        out.append((vc if vc < v else vc - v + VR_ESPECIAIS, w))
        vc += w
    if vc != unid * 64 or (out[-1][0] + out[-1][1]) != VOCAB:
        raise ValueError('Layout do vocabulário reduzido incompleto')
    return out


def emitir_head_faixa(c, nome, x, peso, logits, greedy, *, m, buf, linha=0, largura=TILE_ARGMAX, vocab=0,
                      escala=None, entrada_linha=0):
    """F2-HEAD-RAPIDO: lm_head CORPO61 em faixas de 256 colunas (= tile do
    ARGMAX_PARCIAL) com o argmax parcial fundido, mais o ARGMAX final CORPO63 de sempre.

    Mesma conta por elemento do HEAD em tiles de 16 (cadeia LSU2) e o mesmo (valor, índice) por tile do CORPO62;
    os buffers são os de `emitir_head` + `emitir_argmax` (logits, argmax.valores/indices/nao_finito), em 971
    tarefas em vez de 15 520 + 970 + 1.

    largura=320 (P2-HEAD-TARGET): 776 faixas/parciais [M, 776]. largura=FAIXA_P4:
    PARTES faixas casadas com o grid base do alvo (608/512); o argmax final lê
    parciais [M, PARTES]. A ordem total (chave, -id) preserva o vencedor; logits seguem o mesmo cálculo.
    DRAFT-NUM no gfx950 pode ter faixas de 256 colunas: a tarefa marca PARTES=512 para não confundir
    com a faixa normal de 256/970, sem inserir parâmetro extra no grafo gfx942.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param x: mixer final BF16 [M][HIDDEN]
    @param peso: lm_head [VOCAB][HIDDEN] (BF16; INT8 por canal em binding FP8 com `escala`)
    @param logits: logits [M][VOCAB] (BF16; F32 no modo de conferência da forma W8A16)
    @param greedy: ids I32/I64 de saída (linha `linha`)
    @param m: linhas
    @param buf: fábrica dos intermediários (nome, forma, dtype)
    @param linha: linha do greedy gravada
    @param largura: TILE_ARGMAX, FAIXA_GRADE ou FAIXA_P4
    @param vocab: vocabulário reduzido do draft (0 = completo)
    @param escala: None = peso BF16; escala F32 [VOCAB] = forma W8A16 da faixa P4 (3 + 3M acessos)
    @param entrada_linha: primeira linha de x lida; diferente de zero só na faixa P4 W8A16 do gfx1151
    @return: (ids das faixas, [id do ARGMAX final])
    @throws ValueError: contrato divergente
    @llmdoc PORTE-395 (STUBS §9.serve, saida_w8a16.h `contrato_head_faixa_w8a16`): com `escala` só as faixas P4 do
        vocabulário completo e M 1, 2 ou 4; acessos x, peso (span da faixa), escala (span da faixa) e, por linha,
        logits (BF16 = serve, F32 = conferência do KLD), valor F32 e índice I64 em r·PARTES + faixa. O (valor, id) da
        faixa e o ARGMAX final não mudam com o dtype dos logits. Com entrada_linha, o acesso BF16 começa em
        entrada_linha·HIDDEN no binding original do mixer, conforme contrato_head_faixa_w8a16; não cria cópia/alias.
    """
    from grafo.descritores import Acesso, Modo, Opcode
    if (type(entrada_linha) is not int or entrada_linha < 0
            or entrada_linha and (_ALVO_P4 != 'gfx1151' or escala is None or largura != FAIXA_P4)):
        raise ValueError('Linha de entrada da cabeça exige inteiro >= 0 e faixa P4 W8A16 gfx1151: ' + nome)
    x_ok = (x.forma == (m, HIDDEN) if entrada_linha == 0 else
            len(x.forma) == 2 and x.forma[1] == HIDDEN and entrada_linha + m <= x.forma[0])
    if escala is None:
        peso_ok, logits_ok = peso.dtype == 'bf16', logits.dtype == 'bf16'
    else:
        peso_ok = (peso.dtype == 'fp8' and escala.forma == (VOCAB,) and escala.dtype == 'f32'
                   and escala.categoria == 'peso' and largura == FAIXA_P4 and not vocab and m in (1, 2, 4))
        logits_ok = logits.dtype in ('bf16', 'f32')
    if (m not in TOKENS_HEAD_FAIXA or not x_ok or x.dtype != 'bf16' or peso.forma != (VOCAB, HIDDEN)
            or not peso_ok or peso.categoria != 'peso' or logits.forma != (m, VOCAB)
            or not logits_ok or logits.categoria in ('peso', 'entrada')
            or greedy.elementos < (linha + 1) * m or greedy.elementos % m or greedy.dtype not in ('i32', 'i64')
            or largura not in LARGURAS_FAIXA + (FAIXA_P4,)):
        raise ValueError('Contrato lm_head em faixa U6 (F2) divergente: ' + nome)
    # P4: parciais M x PARTES (608 no gfx942, 512 no gfx950).
    if vocab and largura != FAIXA_P4:
        raise ValueError('Vocabulário reduzido (DRAFT-NUM) só nas faixas P4: ' + nome)
    p4 = largura == FAIXA_P4
    faixas = (faixas_vr(vocab) if vocab else faixas_p4()) if p4 else [
        (col, largura) for col in range(0, VOCAB, largura)]
    partes = len(faixas)
    maximos = buf('argmax.valores', (m, partes), 'f32')
    indices = buf('argmax.indices', (m, partes), 'i64')
    head = []
    for tile, (col, largura) in enumerate(faixas):
        acessos = (Acesso(x.id, Modo.LER, entrada_linha * HIDDEN, m * HIDDEN),
                   Acesso(peso.id, Modo.LER, col * HIDDEN, largura * HIDDEN))
        if escala is not None:
            acessos += (Acesso(escala.id, Modo.LER, col, largura),)
        for r in range(m):
            acessos += (Acesso(logits.id, Modo.GRAVAR, r * VOCAB + col, largura),
                        Acesso(maximos.id, Modo.GRAVAR, r * partes + tile, 1),
                        Acesso(indices.id, Modo.GRAVAR, r * partes + tile, 1))
        parametros = {'M': m, 'N': VOCAB, 'K': HIDDEN, 'CORPO': CORPO_HEAD_U6}
        if p4 and largura == TILE_ARGMAX:
            parametros['PARTES'] = partes  # VR gfx950: distingue largura 256 do tile normal; gfx942 não entra aqui
        head.append(c.tarefa('%s.faixa.%d' % (nome, tile), Opcode.GEMM, inicio=col, quantidade=largura,
                             acessos=acessos, parametros=parametros).id)
    diagnostico = buf('argmax.nao_finito', (m,), 'i32')
    final = c.tarefa(nome + '.argmax.final', Opcode.ARGMAX,
                     acessos=(Acesso(maximos.id, Modo.LER, 0, m * partes),
                              Acesso(indices.id, Modo.LER, 0, m * partes),
                              Acesso(greedy.id, Modo.GRAVAR, linha * m, m),
                              Acesso(diagnostico.id, Modo.GRAVAR, 0, m)),
                     parametros={'M': m, 'N': VOCAB, 'PARTES': partes, 'CORPO': CORPO_ARGMAX_U6}).id
    return head, [final]


PODA_TILES = VOCAB // 16
PESOS_PODA = (('poda.q8', (VOCAB * HIDDEN,), 'fp8'), ('poda.escala', (VOCAB,), 'f32'), ('poda.cota', (VOCAB,), 'f32'))
SAIDAS_PODA = ('poda.inferior', 'poda.superior', 'poda.lista', 'poda.valores', 'poda.indices', 'poda.supfaixa')


def emitir_cabeca_poda(c, nome, x, peso, pesos_poda, greedy, *, m, buf, poda2=False, vocab=0):
    """CABECA-PODA (P2 §164; só a cabeça do draft): o mesmo id da cabeça BF16 em
    faixa P4 lendo a cópia int8 da lm_head (`runtime/cabeca_poda_mi300.py`).

      nível 1  PARTES faixas P4 (CORPO 61 + GEMM_PARCIAL): Â ± cota por coluna; inferior parcial [M, PARTES] e superior
               por tile de 16 colunas [M, 15520];
      lista    1 tarefa (CORPO 63 + SOMAR_PARCIAIS): Lmax e a lista crescente dos tiles que podem conter o vencedor;
      nível 2  PARTES slots (CORPO 61 + ARGMAX_PARCIAL): refaz os tiles da lista com a mesma cadeia BF16 e grava o
               (valor, id) parcial [M, PARTES];
      ARGMAX final P4 de sempre (CORPO 63, PARTES do alvo) -> greedy/draft_ids e diagnóstico não-finito.
    Não há logits [M, VOCAB]: os ids saem da mesma conta (D-P5-21: o serving só lê os ids do draft).

    PODA-2 (`poda2=True`, core --poda-2): a faixa grava também o maior superior por linha (`poda.supfaixa` [M, PARTES],
    acessos por linha inferior/superior/supfaixa) e a lista o lê para só abrir as faixas acima do limiar; mesmo
    nível 2 e mesmo ARGMAX final (o slot j refaz o j-ésimo tile da lista com as duas waves).

    INTEG-P17 (`vocab=V`, core --cabeca-poda --draft-vocab V): a poda varre só o vocabulário reduzido do DRAFT-NUM
    (`faixas_vr(V)`: PARTES faixas em [0, V) + 384 colunas finais); a lista só considera tiles do conjunto e o id é o
    argmax restrito ao conjunto, com os mesmos bits da cabeça DRAFT-NUM completa nessas colunas."""
    from grafo.descritores import Acesso, Modo, Opcode
    q8, esc, cota = pesos_poda
    if (m not in TOKENS_HEAD_FAIXA or x.forma != (m, HIDDEN) or x.dtype != 'bf16' or peso.forma != (VOCAB, HIDDEN)
            or peso.dtype != 'bf16' or peso.categoria != 'peso' or greedy.elementos < m or greedy.elementos % m
            or greedy.dtype not in ('i32', 'i64')
            or any(b.categoria != 'peso' or (b.forma, b.dtype) != (f, d) for b, (_, f, d) in zip(pesos_poda, PESOS_PODA))):
        raise ValueError('Contrato da cabeça podada U6 divergente: ' + nome)
    if type(vocab) is not int or vocab < 0:
        raise ValueError('Vocabulário reduzido da cabeça podada exige V int: ' + nome)
    faixas = faixas_vr(vocab) if vocab else faixas_p4()
    partes = len(faixas)
    # INTEG-P17: com o vocabulário reduzido o superior/lista usam tiles VIRTUAIS ([0, V/16) + os 24 finais), espelho de
    # u6_poda_vt/U6_PODA_TSUP: todo tile do buffer tem escritor; a lista grava tiles reais.
    T = (vocab + (VOCAB - VR_ESPECIAIS)) // 16 if vocab else PODA_TILES
    vt = (lambda tl: tl if tl < vocab // 16 else tl - VR_ESPECIAIS // 16 + vocab // 16) if vocab else (lambda tl: tl)  # noqa: E731
    inf = buf('poda.inferior', (m, partes), 'f32')
    sup = buf('poda.superior', (m, T), 'f32')
    lista = buf('poda.lista', (1 + T,), 'i32')
    if type(poda2) is not bool:
        raise ValueError('PODA-2 exige bool literal: ' + nome)
    supf = buf('poda.supfaixa', (m, partes), 'f32') if poda2 else None
    nivel1 = []
    for tile, (col, larg) in enumerate(faixas):
        acessos = (Acesso(x.id, Modo.LER, 0, m * HIDDEN), Acesso(q8.id, Modo.LER, col * HIDDEN, larg * HIDDEN),
                   Acesso(esc.id, Modo.LER, col, larg), Acesso(cota.id, Modo.LER, col, larg))
        for r in range(m):
            acessos += (Acesso(inf.id, Modo.GRAVAR, r * partes + tile, 1),
                        Acesso(sup.id, Modo.GRAVAR, r * T + vt(col // 16), larg // 16))
            if poda2:
                acessos += (Acesso(supf.id, Modo.GRAVAR, r * partes + tile, 1),)
        nivel1.append(c.tarefa('%s.poda.faixa.%d' % (nome, tile), Opcode.GEMM_PARCIAL, inicio=col, quantidade=larg,
                               acessos=acessos, parametros={'M': m, 'N': VOCAB, 'K': HIDDEN,
                                                            'CORPO': CORPO_HEAD_U6}).id)
    sel = c.tarefa(nome + '.poda.lista', Opcode.SOMAR_PARCIAIS,
                   acessos=(Acesso(inf.id, Modo.LER, 0, m * partes),
                            *((Acesso(supf.id, Modo.LER, 0, m * partes),) if poda2 else ()),
                            Acesso(sup.id, Modo.LER, 0, m * T),
                            Acesso(lista.id, Modo.GRAVAR, 0, 1 + T)),
                   parametros={'M': m, 'N': VOCAB, 'PARTES': partes, 'CORPO': CORPO_ARGMAX_U6}).id
    valores = buf('poda.valores', (m, partes), 'f32')
    indices = buf('poda.indices', (m, partes), 'i64')
    nivel2 = []
    for s in range(partes):
        acessos = (Acesso(x.id, Modo.LER, 0, m * HIDDEN), Acesso(peso.id, Modo.LER, 0, VOCAB * HIDDEN),
                   Acesso(lista.id, Modo.LER, 0, 1 + T))
        for r in range(m):
            acessos += (Acesso(valores.id, Modo.GRAVAR, r * partes + s, 1),
                        Acesso(indices.id, Modo.GRAVAR, r * partes + s, 1))
        nivel2.append(c.tarefa('%s.poda.refazer.%d' % (nome, s), Opcode.ARGMAX_PARCIAL, inicio=s, quantidade=1,
                               acessos=acessos, parametros={'M': m, 'N': VOCAB, 'K': HIDDEN, 'PARTES': partes,
                                                            'CORPO': CORPO_HEAD_U6}).id)
    diagnostico = buf('argmax.nao_finito', (m,), 'i32')
    final = c.tarefa(nome + '.argmax.final', Opcode.ARGMAX,
                     acessos=(Acesso(valores.id, Modo.LER, 0, m * partes), Acesso(indices.id, Modo.LER, 0, m * partes),
                              Acesso(greedy.id, Modo.GRAVAR, 0, m), Acesso(diagnostico.id, Modo.GRAVAR, 0, m)),
                     parametros={'M': m, 'N': VOCAB, 'PARTES': partes, 'CORPO': CORPO_ARGMAX_U6}).id
    return nivel1 + [sel] + nivel2, [final]


def emitir_cabeca_target(c, buf, mixed, *, m, faixa=False, grade=False, p4=False, prefill_ultima_linha=False,
                         logits_f32=False):
    """Fase 1 do U6 no target: lm_head CORPO61 → argmax 62/63 → greedy I32 [M] (saída), sobre o mixer final.

    Emissão única do encaixe de produção (`ProdutorSaida.emitir_saida`) e do harness (`--cadeia-cabeca-target`).
    faixa=False: tiles de 16 colunas + 970 ARGMAX_PARCIAL + ARGMAX (lista/SHA de sempre). faixa=True (P2-HEAD-TARGET):
    `emitir_head_faixa`, 970 faixas de 256 colunas com o argmax parcial fundido
    e o mesmo ARGMAX final; mesmos buffers (logits, argmax.valores/indices/nao_finito, greedy) e a mesma conta por
    elemento da cadeia LSU2, em 971 tarefas em vez de 16 491. grade=True (core --head-faixa-grade): 776 faixas de 320
    colunas casadas com o grid (777 tarefas).

    @param c: construtor do grafo
    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @param mixed: mixer final BF16 [M][HIDDEN]
    @param m: linhas
    @param faixa: faixas com o argmax parcial fundido
    @param grade: faixas de 320 colunas (só com faixa)
    @param p4: faixas P4 W8A16 do gfx1151 (só com faixa)
    @param prefill_ultima_linha: bool explícito; só gfx1151/P4 e M16,32,64, com uma única sequência
    @param logits_f32: True = logits F32 para conferência do KLD, só na cabeça P4 W8A16
    @return: dict com head, argmax, logits, greedy e marcadores do caminho
    @throws ValueError: flags incompatíveis ou prefill fora do contrato
    @llmdoc Prefill lê mixed[M-1,:] BF16 pelo span da entrada da cabeça M1, inclusive em M16,
        independentemente de TOKENS_HEAD_FAIXA. Logits BF16/F32[1,VOCAB], greedy I32[1]; não altera decode/CDNA.
        No verify, conserva as M linhas; a conferência só muda o dtype dos logits, não o argmax.
    """
    if (type(faixa) is not bool or type(grade) is not bool or grade and not faixa or type(p4) is not bool
            or type(prefill_ultima_linha) is not bool or type(logits_f32) is not bool
            or p4 and (not faixa or grade) or logits_f32 and not p4):
        raise ValueError('Cabeça target U6: faixa/grade/p4/logits_f32 exigem bool literal (grade e p4 só com faixa, '
                         'exclusivos; logits_f32 só com p4)')
    if prefill_ultima_linha and (_ALVO_P4 != 'gfx1151' or not p4 or not faixa or m not in (16, 32, 64)
                                 or mixed.forma != (m, HIDDEN) or mixed.dtype != 'bf16'):
        raise ValueError('Prefill última-linha U6 exige gfx1151, P4, M16/32/64 e mixer BF16 [M,2560]')
    # A faixa só existe para M de um bloco LSU2 (TOKENS_HEAD_FAIXA: B1..B4 do target, M=4B<=16); B5..B8 (M=20..32)
    # seguem nos tiles de 16 colunas, que o core com --head-faixa continua admitindo (r178: sem este corte o grupo
    # target M>=20 caía no fallback por contrato e o MoE Original ganhava bindings do bridge).
    lm, lm_escala = lm_head_pesos(buf)
    from runtime.recorte_grid import recorte_do_alvo
    if prefill_ultima_linha or p4 and faixa and m not in TOKENS_HEAD_FAIXA and recorte_do_alvo() is not None:
        # PORTE-395: lê diretamente o span da última linha; COPIAR genérico só aceita F32, não BF16.
        logits = (buf('target', 'logits', (1, VOCAB), 'intermediario', 'f32') if logits_f32
                  else buf('target', 'logits', (1, VOCAB)))
        greedy = buf('target', 'greedy', (1,), 'saida', 'i32')
        interm = lambda n, f, d: buf('target', n, f, 'intermediario', d)  # noqa: E731
        head, argmax = emitir_head_faixa(c, 'target.lm_head', mixed, lm, logits, greedy, m=1, buf=interm,
                                         largura=FAIXA_P4, escala=lm_escala, entrada_linha=m - 1)
        return dict(head=head, argmax=argmax, logits=logits, greedy=greedy, cabeca_faixa=True, cabeca_faixa_p4=True,
                    ultima_linha=True)
    faixa = faixa and m in TOKENS_HEAD_FAIXA
    grade = grade and faixa
    p4 = p4 and faixa
    if logits_f32 and (not p4 or lm_escala is None):
        raise ValueError('Logits F32 (conferência) só na faixa P4 da cabeça W8A16 do gfx1151 (M <= 16)')
    logits = buf('target', 'logits', (m, VOCAB), 'intermediario', 'f32') if logits_f32 else buf('target', 'logits',
                                                                                                 (m, VOCAB))
    greedy = buf('target', 'greedy', (m,), 'saida', 'i32')
    interm = lambda n, f, d: buf('target', n, f, 'intermediario', d)  # noqa: E731
    if faixa:
        head, argmax = emitir_head_faixa(c, 'target.lm_head', mixed, lm, logits, greedy, m=m, buf=interm,
                                         largura=FAIXA_P4 if p4 else FAIXA_GRADE if grade else TILE_ARGMAX,
                                         escala=lm_escala)
        return dict(head=head, argmax=argmax, logits=logits, greedy=greedy, cabeca_faixa=True,
                    **({'cabeca_faixa_grade': True} if grade else {}), **({'cabeca_faixa_p4': True} if p4 else {}))
    return dict(head=emitir_head(c, 'target.lm_head', mixed, lm, logits, m=m),
                argmax=emitir_argmax(c, 'target.argmax', logits, greedy, m=m, buf=interm), logits=logits, greedy=greedy)


def emitir_argmax(c, nome, logits, greedy, *, m, buf, linha=0):
    """Decode.argmax (tile 256) com CORPO explícito; greedy I32/I64 em [linha*M, (linha+1)*M)."""
    from grafo.descritores import Acesso, Modo, Opcode
    if (logits.forma != (m, VOCAB) or logits.dtype != 'bf16' or greedy.elementos < (linha + 1) * m
            or greedy.elementos % m or greedy.dtype not in ('i32', 'i64')):
        raise ValueError('Contrato argmax U6 divergente: ' + nome)
    maximos = buf('argmax.valores', (m, PARTES_ARGMAX), 'f32')
    indices = buf('argmax.indices', (m, PARTES_ARGMAX), 'i64')
    ids = []
    for tile, i in enumerate(range(0, VOCAB, TILE_ARGMAX)):
        n = min(TILE_ARGMAX, VOCAB - i)
        acessos = []
        for r in range(m):
            acessos += [Acesso(logits.id, Modo.LER, r * VOCAB + i, n),
                        Acesso(maximos.id, Modo.GRAVAR, r * PARTES_ARGMAX + tile, 1),
                        Acesso(indices.id, Modo.GRAVAR, r * PARTES_ARGMAX + tile, 1)]
        ids.append(c.tarefa('%s.parcial.%d' % (nome, i), Opcode.ARGMAX_PARCIAL, inicio=i, quantidade=n,
                            acessos=tuple(acessos), parametros={'M': m, 'N': VOCAB,
                                                                'CORPO': CORPO_ARGMAX_PARCIAL_U6}).id)
    # Diagnóstico por linha (0 finito, 1 NaN, 2 +inf, 3 -inf): só contador; o greedy é o do Original.
    diagnostico = buf('argmax.nao_finito', (m,), 'i32')
    ids.append(c.tarefa(nome + '.final', Opcode.ARGMAX,
                        acessos=(Acesso(maximos.id, Modo.LER, 0, m * PARTES_ARGMAX),
                                 Acesso(indices.id, Modo.LER, 0, m * PARTES_ARGMAX),
                                 Acesso(greedy.id, Modo.GRAVAR, linha * m, m),
                                 Acesso(diagnostico.id, Modo.GRAVAR, 0, m)),
                        parametros={'M': m, 'N': VOCAB, 'PARTES': PARTES_ARGMAX, 'CORPO': CORPO_ARGMAX_U6}).id)
    return ids


def emitir_verificacao(c, nome, ids, greedy, tokens, num_bonus, proximo, *, requests, T):
    """CORPO64 por request: porta do rejection_greedy_sample_kernel (num_spec_steps=T-1)."""
    from grafo.descritores import Acesso, Modo, Opcode
    m = requests * T
    if (ids.dtype not in ('i32', 'i64') or ids.elementos < m or greedy.elementos != m or tokens.forma != (requests, T)
            or tokens.dtype != 'i32' or num_bonus.forma != (requests,) or proximo.forma != (requests,)
            or num_bonus.dtype != 'i32' or proximo.dtype != 'i32'):
        raise ValueError('Contrato verificação MTP U6 divergente')
    return [c.tarefa('%s.req%d' % (nome, b), Opcode.COPIAR, requisicao=b, quantidade=T,
                     acessos=(Acesso(ids.id, Modo.LER, b * T, T), Acesso(greedy.id, Modo.LER, b * T, T),
                              Acesso(tokens.id, Modo.GRAVAR, b * T, T), Acesso(num_bonus.id, Modo.GRAVAR, b, 1),
                              Acesso(proximo.id, Modo.GRAVAR, b, 1)),
                     parametros={'M': m, 'TAMANHO': T, 'CORPO': CORPO_VERIFICAR_MTP_U6}).id for b in range(requests)]


def emitir_ids_draft(c, nome, ids, num_bonus, proximo, saida, *, requests, T):
    """CORPO67: input_ids[1:N+1] com scatter do próximo token na âncora (passada 0)."""
    from grafo.descritores import Acesso, Modo, Opcode
    m = requests * T
    if ids.elementos < m + 1 or saida.forma != (m,) or saida.dtype != 'i32':
        raise ValueError('Ids draft U6 exigem ids da verificação com M+1 elementos')
    return [c.tarefa('%s.req%d' % (nome, b), Opcode.COPIAR, requisicao=b, quantidade=T,
                     acessos=(Acesso(ids.id, Modo.LER, b * T + 1, T), Acesso(num_bonus.id, Modo.LER, b, 1),
                              Acesso(proximo.id, Modo.LER, b, 1), Acesso(saida.id, Modo.GRAVAR, b * T, T)),
                     parametros={'M': m, 'TAMANHO': T, 'CORPO': CORPO_IDS_DRAFT_U6}).id for b in range(requests)]


def emitir_selecao_hidden(c, nome, origem, num_bonus, destino, *, requests, T):
    """CORPO65: hidden HC na âncora b*T+num_bonus[b] (cópia de bits)."""
    from grafo.descritores import Acesso, Modo, Opcode
    w = HC * HIDDEN
    if origem.forma != (requests * T, w) or destino.forma != (requests, w):
        raise ValueError('Seleção hidden U6 divergente')
    return [c.tarefa('%s.req%d' % (nome, b), Opcode.COPIAR, requisicao=b, quantidade=w,
                     acessos=(Acesso(origem.id, Modo.LER, b * T * w, T * w), Acesso(num_bonus.id, Modo.LER, b, 1),
                              Acesso(destino.id, Modo.GRAVAR, b * w, w)),
                     parametros={'TAMANHO': T, 'DIM': w, 'CORPO': CORPO_SELECIONAR_HIDDEN_U6}).id
            for b in range(requests)]


def emitir_norma_draft(c, nome, x, peso, y, *, linhas, largura):
    import struct
    from grafo.descritores import Acesso, Modo, Opcode
    eps = struct.unpack('<I', struct.pack('<f', 1e-6))[0]
    return [c.tarefa('%s.r%d' % (nome, r), Opcode.NORMA, requisicao=r, quantidade=largura,
                     acessos=(Acesso(x.id, Modo.LER, r * largura, largura), Acesso(peso.id, Modo.LER, 0, largura),
                              Acesso(y.id, Modo.GRAVAR, r * largura, largura)),
                     parametros={'GEMMA': 1, 'EPS_BITS': eps, 'CORPO': CORPO_NORMA_DRAFT_U6}).id
            for r in range(linhas)]


def emitir_fc_draft(c, nome, x, peso, y, *, linhas):
    """CORPO68: blocos de até 32 linhas x tiles de 16 colunas; TAMANHO = linhas da chamada (árvore Original)."""
    from grafo.descritores import Acesso, Modo, Opcode
    ids = []
    for row0 in range(0, linhas, 32):
        h = min(32, linhas - row0)
        for col in range(0, HIDDEN, 16):
            ids.append(c.tarefa('%s.%d.%d' % (nome, row0, col // 16), Opcode.GEMM, inicio=col, quantidade=16,
                                acessos=(Acesso(x.id, Modo.LER, row0 * HIDDEN, h * HIDDEN),
                                         Acesso(peso.id, Modo.LER, col * HIDDEN, 16 * HIDDEN))
                                + tuple(Acesso(y.id, Modo.GRAVAR, (row0 + r) * HIDDEN + col, 16) for r in range(h)),
                                parametros={'M': h, 'N': HIDDEN, 'K': HIDDEN, 'TAMANHO': linhas,
                                            'CORPO': CORPO_FC_DRAFT_U6}).id)
    return ids


COLUNAS_FC_DRAFT_W8A16 = 32  # colunas por tarefa do FC W8A16 (a prova do prólogo da §9.draft: 80 tarefas por FC)
LINHAS_TAREFA_FC_DRAFT_W8A16 = 32  # teto de linhas por tarefa do CORPO 68 (contrato_fc_draft_w8a16: M <= 32)
LINHAS_FC_DRAFT_W8A16_MAXIMAS = 256  # fc_hidden da maior forma do draft-prefill (4 linhas por token, M <= 64)


def emitir_fc_draft_w8a16(c, nome, x, peso, escala, y, *, linhas, colunas=COLUNAS_FC_DRAFT_W8A16):
    """CORPO 68 W8A16 (F3-saída, STUBS §9.draft): fc_embedding/fc_hidden do MTP com peso INT8 por canal e saída F32.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param x: ativação BF16 [linhas][HIDDEN] (normado RNE da NORMA CORPO 69 a16)
    @param peso: peso INT8 [HIDDEN][HIDDEN] em binding FP8 de 1 B
    @param escala: escala F32 [HIDDEN] por linha de saída
    @param y: saída F32 (ou BF16) [linhas][HIDDEN]
    @param linhas: linhas do FC (fc_embedding: M; fc_hidden: 4M), 1..256
    @param colunas: colunas por tarefa (múltiplo de 16 até 256)
    @return: list de ids
    @throws ValueError: contrato divergente
    @llmdoc Acessos 3 + m (contrato_fc_draft_w8a16): a0 x BF16 (r0·K, m·K), a1 peso (c0·K, q·K), a2 escala (c0, q),
        a[3+r] saída ((r0 + r)·N + c0, q); parâmetros M = m, N, K e CORPO 68, sem TAMANHO nem FP8. Até 32 linhas é uma
        fatia só (r0 = 0, m = linhas), com os mesmos nomes e a mesma ordem de sempre. Acima de 32 as linhas vão em
        fatias de 32 a partir de r0 = 0 (a última pode ser menor): o corpo anda cada fatia em grupos de 4, 2 e 1 a
        partir de r0, e como r0 é múltiplo de 4 os grupos são os mesmos de uma tarefa única sobre todas as linhas;
        cada linha de saída tem a mesma soma (mesmas unidades INT8 e a mesma borboleta do grupo de 4).
    """
    from grafo.descritores import Acesso, Modo, Opcode
    if (type(linhas) is not int or not 1 <= linhas <= LINHAS_FC_DRAFT_W8A16_MAXIMAS or type(colunas) is not int
            or colunas % 16 or not 16 <= colunas <= 256 or HIDDEN % colunas or x.dtype != 'bf16'
            or x.elementos != linhas * HIDDEN
            or peso.forma != (HIDDEN, HIDDEN) or peso.dtype != 'fp8' or peso.categoria != 'peso'
            or escala.forma != (HIDDEN,) or escala.dtype != 'f32' or escala.categoria != 'peso'
            or y.elementos != linhas * HIDDEN or y.dtype not in ('bf16', 'f32') or y.categoria in ('peso', 'entrada')):
        raise ValueError('Contrato FC W8A16 do draft (CORPO 68) divergente: ' + nome)
    fatias = [(r0, min(LINHAS_TAREFA_FC_DRAFT_W8A16, linhas - r0))
              for r0 in range(0, linhas, LINHAS_TAREFA_FC_DRAFT_W8A16)]
    return [c.tarefa(('%s.%d' % (nome, c0)) if len(fatias) == 1 else ('%s.%d.%d' % (nome, r0, c0)),
                     Opcode.GEMM, inicio=c0, quantidade=colunas,
                     acessos=(Acesso(x.id, Modo.LER, r0 * HIDDEN, m * HIDDEN),
                              Acesso(peso.id, Modo.LER, c0 * HIDDEN, colunas * HIDDEN),
                              Acesso(escala.id, Modo.LER, c0, colunas))
                     + tuple(Acesso(y.id, Modo.GRAVAR, (r0 + r) * HIDDEN + c0, colunas) for r in range(m)),
                     parametros={'M': m, 'N': HIDDEN, 'K': HIDDEN, 'CORPO': CORPO_FC_DRAFT_U6}).id
            for r0, m in fatias for c0 in range(0, HIDDEN, colunas)]


def emitir_fusao(c, nome, fh, fe, x0, *, linhas):
    from grafo.descritores import Acesso, Modo, Opcode
    return [c.tarefa('%s.r%d' % (nome, r), Opcode.SOMAR, requisicao=r, quantidade=HC * HIDDEN,
                     acessos=(Acesso(fh.id, Modo.LER, r * HC * HIDDEN, HC * HIDDEN), Acesso(fe.id, Modo.LER, r * HIDDEN, HIDDEN),
                              Acesso(x0.id, Modo.GRAVAR, r * HC * HIDDEN, HC * HIDDEN)),
                     parametros={'HC': HC, 'HIDDEN': HIDDEN, 'CORPO': CORPO_FUNDIR_DRAFT_U6}).id for r in range(linhas)]


PESOS_PROLOGO_MTP = (('embed_tokens', (VOCAB, HIDDEN)), ('pre_fc_norm_embedding', (HIDDEN,)),
                     ('pre_fc_norm_hidden', (HC * HIDDEN,)), ('fc_embedding', (HIDDEN, HIDDEN)),
                     ('fc_hidden', (HIDDEN, HIDDEN)))


def emitir_prologo_mtp(c, buf, x0, *, m, dtype_normas=None, prefixo='draft::mtp'):
    """R48: prólogo do draft MTP para o child do grupo draft (sem U4b), com as entradas do forward draft:
    ids (I32) e hidden HC (M x 4H BF16) como entradas readonly; pesos `<prefixo>.<nome>.weight` do draft
    (embed_tokens próprio do draft); X0 `x0` (M x 4H) escrito pela soma. Mesmos corpos do U4b (60/69/68/66):
      embedding HC1 → pre_fc_norm_embedding → fc_embedding (M linhas)
      pre_fc_norm_hidden (feixe 4H) → fc_hidden (4M linhas) → soma fc_hidden + fc_embedding[:, None] → X0.
    dtype_normas: {'pre_fc_norm_embedding': 'bf16'|'f32', ...} (peso real; padrão bf16). Devolve os buffers."""
    if type(m) is not int or not 1 <= m <= 32:
        raise ValueError('Prólogo MTP exige M 1..32 (fc_hidden com 4M <= 128 linhas)')
    if x0.forma != (m, HC * HIDDEN) or x0.dtype != 'bf16' or x0.categoria in ('peso', 'entrada'):
        raise ValueError('X0 do prólogo MTP exige M x 4H BF16 escrito pela lista')
    dn = dict(dtype_normas or {})
    pb = lambda n, f, cat='intermediario', d='bf16': buf(prefixo, n, f, cat, d)  # noqa: E731
    b = {'input_ids': pb('input_ids', (m,), 'entrada', 'i32'), 'hidden_states': pb('hidden_states', (m, HC * HIDDEN), 'entrada')}
    w = {n: pb(n + '.weight', f, 'peso', dn.get(n, 'bf16')) for n, f in PESOS_PROLOGO_MTP}
    b.update(embedding=pb('embedding', (m, HIDDEN)), e_n=pb('pre_fc_norm_embedding.saida', (m, HIDDEN)),
             e_fc=pb('fc_embedding.saida', (m, HIDDEN)), h_n=pb('pre_fc_norm_hidden.saida', (m, HC * HIDDEN)),
             h_fc=pb('fc_hidden.saida', (m, HC * HIDDEN)), x0=x0)
    emitir_embedding(c, prefixo + '.embedding', b['input_ids'], w['embed_tokens'], b['embedding'], m=m, hc=1)
    emitir_norma_draft(c, prefixo + '.pre_fc_norm_embedding', b['embedding'], w['pre_fc_norm_embedding'], b['e_n'],
                       linhas=m, largura=HIDDEN)
    emitir_fc_draft(c, prefixo + '.fc_embedding', b['e_n'], w['fc_embedding'], b['e_fc'], linhas=m)
    emitir_norma_draft(c, prefixo + '.pre_fc_norm_hidden', b['hidden_states'], w['pre_fc_norm_hidden'], b['h_n'],
                       linhas=m, largura=HC * HIDDEN)
    emitir_fc_draft(c, prefixo + '.fc_hidden', b['h_n'], w['fc_hidden'], b['h_fc'], linhas=m * HC)
    emitir_fusao(c, prefixo + '.fundir', b['h_fc'], b['e_fc'], x0, linhas=m)
    b['pesos'] = w
    return b


def grafo_prologo_mtp(m, *, dtype_normas=None):
    """Lista isolada do prólogo (mesmos nomes do grupo draft do encaixe) + FIM, para a prova por bits na GPU."""
    from grafo.descritores import Construtor, Grafo, Opcode
    c = Construtor()
    bufs = {}

    def buf(alias, nome, forma, categoria='intermediario', dtype='bf16'):
        chave = alias + '.' + nome
        if chave not in bufs:
            bufs[chave] = c.buffer(chave, forma, dtype, categoria)
        return bufs[chave]
    x0 = buf('draft::model.layers.0.attn_hyper_connection', 'hyper_input', (m, HC * HIDDEN))
    emitir_prologo_mtp(c, buf, x0, m=m, dtype_normas=dtype_normas)
    c.tarefa('fim', Opcode.FIM, dependencias=tuple(range(len(c.tarefas))))
    return Grafo(c.buffers, c.tarefas, {'prova': 'prologo-draft-r48', 'lote': m})


def _emitir_modulo_hc(c, buf, alvo, x, m, prefixo, *, produtor_bloco=None):
    """Mesmo encadeamento de grafo_hc_48 (mix → bloco → inject/injetar) para um módulo draft.

    Pesos são compartilhados entre passadas (nome sem prefixo); ativações levam o prefixo
    da passada. Devolve (X', mixed) — X' None no mixer final.
    """
    from runtime.norma_hc_atom_mi300 import (CONTRATOS_GEMM_HC, emitir_down_silu_up_mix, emitir_gemm_hc,
                                             emitir_norma_hc, emitir_residual_hc, hc_nao_fundido_ativo, plano_norma)
    # PORTE-HC-RESTO: o módulo draft é mix()/combine() do Original (down/inject não fundidos, ksd G8 no gfx950).
    with hc_nao_fundido_ativo(True):
        return _emitir_modulo_hc_corpo(c, buf, alvo, x, m, prefixo, produtor_bloco=produtor_bloco)


def _emitir_modulo_hc_corpo(c, buf, alvo, x, m, prefixo, *, produtor_bloco=None):
    from runtime.norma_hc_atom_mi300 import (CONTRATOS_GEMM_HC, emitir_down_silu_up_mix, emitir_gemm_hc,
                                             emitir_norma_hc, emitir_residual_hc, plano_norma)
    base, act = alvo.alias, prefixo + alvo.alias
    largura, posto = HC * HIDDEN, CONTRATOS_GEMM_HC['down'][1]
    w = {n: buf(base, 'hc_norm.weight', (largura,), 'peso') if n == 'norma' else
         buf(base, CONTRATOS_GEMM_HC[n][0] + '.weight', (CONTRATOS_GEMM_HC[n][1], CONTRATOS_GEMM_HC[n][2]), 'peso')
         for n in ('norma', 'down', 'up') + (() if alvo.ramo == 'final' else ('inject',))}
    normed = buf(act, 'hc_norm.saida', (m, largura))
    down, silu = buf(act, 'input_mix_weight_down.saida', (m, posto)), buf(act, 'scaled_silu.saida', (m, posto))
    up, mixed = buf(act, 'input_mix_weight_up.saida', (m, largura)), buf(act, 'mix.saida', (m, HIDDEN))
    emitir_norma_hc(plano_norma(tokens=m), c, x, w['norma'], normed, prefixo=act + '.hc_norm.')
    # R72: fusão opcional pelo contexto; PROF-FUSAO: up+misturar opcional pelo contexto.
    emitir_down_silu_up_mix(c, (act + '.input_mix_weight_down', act + '.scaled_silu', act + '.input_mix_weight_up'),
                            act + '.mix_gated_mean', normed, w['down'], down, silu, w['up'], up, mixed, tokens=m)
    if alvo.ramo == 'final':
        return None, mixed
    raw = buf(act, 'block_inject.raw', (m, HC))
    emitir_gemm_hc(c, act + '.block_inject_weight', 'inject', normed, w['inject'], raw, tokens=m)
    bloco = produtor_bloco(c, alvo, mixed, buf, m) if produtor_bloco is not None else None
    if bloco is None:
        # Fronteira externa (QSA/MoE draft, U4/U5): saída do bloco é entrada readonly.
        saida_bloco = buf(act, 'bloco.saida', (m, HIDDEN), 'entrada')
    else:
        saida_bloco = c.buffers[bloco['saida']]
    x2 = buf(act, 'hyper_output', (m, largura))
    emitir_residual_hc(c, act + '.combine_inject', 'injetar', (x, saida_bloco, raw), x2, tokens=m)
    return x2, mixed


def plano_passo_u6(*, requests, tokens_request=4, passos_draft=3):
    vals = (requests, tokens_request, passos_draft)
    if any(type(v) is not int for v in vals):
        raise ValueError('Plano U6 exige inteiros literais')
    m = requests * tokens_request
    if (not 1 <= requests <= 8 or tokens_request not in (1, 2, 3, 4) or m not in TOKENS_U6
            or (tokens_request == 1) != (passos_draft == 0) or passos_draft not in (0, tokens_request - 1)):
        raise ValueError('U6: B1-8; sem MTP T1/0 passos; MTP T=passos+1 (MTP3: T4/3), M em TOKENS_HC_U2')
    return dict(B=requests, T=tokens_request, M=m, passos_draft=passos_draft, mtp=passos_draft > 0)


def emitir_saida_target(c, buf, x_final, mixed, p, *, ids, produtor_bloco_draft=None, logits_f32=False,
                        passadas_draft_a16=0):
    """Consumidor do mixer final target: lm_head → argmax → [verificação → draft 2ª fase | draft a16 encadeado].

    @param c: construtor do grafo
    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @param x_final: hidden HC do target (entrada da passada 0 do draft)
    @param mixed: mixer final BF16 [M][HIDDEN]
    @param p: plano de plano_passo_u6
    @param ids: input_ids do target
    @param produtor_bloco_draft: emissor dos blocos do draft por passada (None = blocos externos)
    @param logits_f32: True = logits do target em F32 (modo de conferência do KLD, só na forma W8A16 do gfx1151)
    @param passadas_draft_a16: 0 = sem draft a16; N (1..3) = N passadas do draft do MTP no regime a16 encadeadas
        depois do argmax do alvo (decode M1 do gfx1151, draft_mtp_a16_395.emitir_passadas_draft_a16)
    @return: dict com as tarefas e os ids dos buffers de saída
    @throws ValueError: logits F32 sem a cabeça W8A16, draft a16 fora do decode M1 W8A16 ou contrato de um emissor
        divergente
    @llmdoc PORTE-395: no gfx1151 a cabeça é a faixa P4 W8A16 (lm_head INT8 por canal + escala, STUBS §9.serve); o
        serve publica logits BF16 e a conferência F32, com o mesmo argmax. As passadas do draft usam o mesmo lm_head.
        O draft a16 (§9.draft) lê o argmax do alvo como id da 1ª passada e o resíduo F32 do alvo (x_final) como h.
    """
    B, T, M = p['B'], p['T'], p['M']
    lm, lm_escala = lm_head_pesos(buf)
    if logits_f32 and lm_escala is None:
        raise ValueError('Logits F32 (conferência) só na cabeça W8A16 do gfx1151')
    if passadas_draft_a16 and (p['mtp'] or M != 1 or lm_escala is None):
        raise ValueError('Draft a16 encadeado só no decode M1 sem verificação MTP, com a cabeça W8A16 do gfx1151')
    info = {'mtp': p['mtp']}
    logits = buf('target', 'logits', (M, VOCAB), 'intermediario', 'f32') if logits_f32 else buf('target', 'logits',
                                                                                                 (M, VOCAB))
    greedy = buf('target', 'greedy', (M,), 'intermediario' if p['mtp'] else 'saida', 'i32')
    # PORTE-395: no alvo com recorte pelo grid (gfx1151) as cabeças do passo único (target e passadas do draft) saem nas
    # faixas P4 do alvo com o argmax parcial fundido (320 faixas = 4 por CTA do grid 80), não em 15 520 tiles de 16
    # colunas + 970 ARGMAX_PARCIAL; nos alvos CDNA, a emissão de sempre.
    from runtime.recorte_grid import recorte_do_alvo
    cabeca_p4 = recorte_do_alvo() is not None
    if cabeca_p4:
        info['head'], info['argmax'] = emitir_head_faixa(
            c, 'target.lm_head', mixed, lm, logits, greedy, m=M,
            buf=lambda n, f, d: buf('target', n, f, 'intermediario', d), largura=FAIXA_P4, escala=lm_escala)
    else:
        info['head'] = emitir_head(c, 'target.lm_head', mixed, lm, logits, m=M)
        info['argmax'] = emitir_argmax(c, 'target.argmax', logits, greedy, m=M,
                                       buf=lambda n, f, d: buf('target', n, f, 'intermediario', d))
    if not p['mtp']:
        info['saidas'] = {'greedy': greedy.id}
        if passadas_draft_a16:
            from runtime.draft_mtp_a16_395 import emitir_passadas_draft_a16
            info['draft_a16'] = emitir_passadas_draft_a16(c, buf, x_final, greedy, passadas=passadas_draft_a16)
            info['saidas']['draft_ids'] = [d['ids'] for d in info['draft_a16']['passadas']]
        return info
    tokens = buf('mtp', 'tokens', (B, T), 'saida', 'i32')
    nb = buf('mtp', 'num_bonus', (B,), 'saida', 'i32')
    prox = buf('mtp', 'proximo_token', (B,), 'saida', 'i32')
    info['verificar'] = emitir_verificacao(c, 'mtp.verificar', ids, greedy, tokens, nb, prox, requests=B, T=T)
    # ---- Fase 2: draft (3 passadas encadeadas na mesma lista; sem sync de host). ----
    from runtime.norma_hc_atom_mi300 import AlvoHC, RAMOS_HC
    alvos = [AlvoHC(0, r, 'draft') for r in RAMOS_HC]
    final = AlvoHC(None, 'final', 'draft')
    pesos = {n: buf('draft::mtp', n, forma, 'peso') for n, forma in
             (('pre_fc_norm_embedding.weight', (HIDDEN,)), ('pre_fc_norm_hidden.weight', (HC * HIDDEN,)),
              ('fc_embedding.weight', (HIDDEN, HIDDEN)), ('fc_hidden.weight', (HIDDEN, HIDDEN)))}
    rascunhos = buf('mtp', 'draft_token_ids', (p['passos_draft'], B), 'saida', 'i32')  # [3,B]; ATOM usa [B,3]
    hidden, ids_d, passos = x_final, None, []
    for k in range(p['passos_draft']):
        mk = M if k == 0 else B
        pref = 'draft::p%d::' % k
        pb = lambda n, f, d='bf16', cat='intermediario': buf(pref + 'mtp', n, f, cat, d)
        if k == 0:
            ids_d, ids_off = pb('input_ids', (M,), 'i32'), 0
            emitir_ids_draft(c, pref + 'ids', ids, nb, prox, ids_d, requests=B, T=T)
        emb = pb('embedding', (mk, HIDDEN))
        emitir_embedding(c, pref + 'embedding', ids_d, lm_emb(buf), emb, m=mk, hc=1, deslocamento=ids_off,
                         escala=escala_emb(buf))
        e_n, e_fc = pb('pre_fc_norm_embedding.saida', (mk, HIDDEN)), pb('fc_embedding.saida', (mk, HIDDEN))
        emitir_norma_draft(c, pref + 'pre_fc_norm_embedding', emb, pesos['pre_fc_norm_embedding.weight'], e_n,
                           linhas=mk, largura=HIDDEN)
        emitir_fc_draft(c, pref + 'fc_embedding', e_n, pesos['fc_embedding.weight'], e_fc, linhas=mk)
        h_n, h_fc = pb('pre_fc_norm_hidden.saida', (mk, HC * HIDDEN)), pb('fc_hidden.saida', (mk, HC * HIDDEN))
        emitir_norma_draft(c, pref + 'pre_fc_norm_hidden', hidden, pesos['pre_fc_norm_hidden.weight'], h_n,
                           linhas=mk, largura=HC * HIDDEN)
        emitir_fc_draft(c, pref + 'fc_hidden', h_n, pesos['fc_hidden.weight'], h_fc, linhas=mk * HC)
        x = pb('hyper_input', (mk, HC * HIDDEN))
        emitir_fusao(c, pref + 'fundir', h_fc, e_fc, x, linhas=mk)
        # R33: o produtor dos blocos draft recebe a passada e o prefixo de ativações
        # (pesos/pools do draft compartilhados; ativações por passada).
        pbk = None if produtor_bloco_draft is None else (
            lambda c_, alvo_, mixed_, buf_, m_, _k=k, _p=pref: produtor_bloco_draft(c_, alvo_, mixed_, buf_, m_,
                                                                                      passada=_k, prefixo=_p))
        for alvo in alvos:
            x, _ = _emitir_modulo_hc(c, buf, alvo, x, mk, pref, produtor_bloco=pbk)
        if k == 0:
            sel = pb('hidden_ancora', (B, HC * HIDDEN))
            emitir_selecao_hidden(c, pref + 'selecionar', x, nb, sel, requests=B, T=T)
            x = sel
        _, mixed_d = _emitir_modulo_hc(c, buf, final, x, B, pref)
        logits_d = pb('logits', (B, VOCAB))
        # d_{k+1} publicado direto na linha k de draft_token_ids [passos,B] (writer único por faixa).
        if cabeca_p4:
            emitir_head_faixa(c, pref + 'lm_head', mixed_d, lm, logits_d, rascunhos, m=B,
                              buf=lambda n, f, dt: pb(n, f, dt), linha=k, largura=FAIXA_P4, escala=lm_escala)
        else:
            emitir_head(c, pref + 'lm_head', mixed_d, lm, logits_d, m=B)
            emitir_argmax(c, pref + 'argmax', logits_d, rascunhos, m=B, buf=lambda n, f, dt: pb(n, f, dt), linha=k)
        passos.append({'passo': k, 'M': mk, 'draft_token_ids_linha': k})
        hidden, ids_d, ids_off = x, rascunhos, k * B
    info['draft'] = passos
    info['saidas'] = {'tokens': tokens.id, 'num_bonus': nb.id, 'proximo_token': prox.id,
                      'draft_token_ids': rascunhos.id, 'greedy_target': greedy.id}
    return info


def emitir_cabeca_draft(c, buf, mixed, *, m, prefixo='draft::mtp', faixa=False, grade=False, p4=False, poda=False,
                        poda2=False, vocab=0):
    """F2 (cabeça do draft no child da passada, encaixe N5 com prólogo R48 + âncora R53, sem U4b).

    Mesmos corpos 61/62/63 da cabeça target e da 2ª fase U6 sobre o mixer final do draft, em M=B linhas
    (FIRST: as linhas âncora selecionadas pelo CORPO65; MID: as B linhas da passada) — a forma de
    `Qwen4ExpMTP.compute_draft_ids` → `ParallelLMHead.compute_argmax_token` (tgemm.mm BF16 + topk_select
    k=1 tie="low"). Peso readonly `lm_head.weight` (o draft compartilha o lm_head do target: o encaixe
    confere a identidade). Ids I32 [B] em `<prefixo>.draft_ids` (saída do child), logits BF16 [B, VOCAB]
    intermediários; o caller copia os ids para o `out` do Original.

    F2-HEAD-RAPIDO (`faixa=True`, core --head-faixa): o mesmo lm_head/argmax em faixas de 256 colunas com o
    argmax parcial fundido (`emitir_head_faixa`): mesmos buffers e bits, 971 tarefas em vez de 16 491.

    CABECA-PODA (`poda=True`, core --cabeca-poda, exige faixa P4): `emitir_cabeca_poda`, os mesmos `draft_ids` e
    `argmax.nao_finito` pela cópia int8 + refazer exato; sem `logits` (D-P5-21)."""
    if (type(m) is not int or not 1 <= m <= 8 or mixed.forma != (m, HIDDEN) or type(faixa) is not bool
            or type(grade) is not bool or grade and not faixa or type(p4) is not bool or p4 and (not faixa or grade)
            or type(poda) is not bool or poda and not p4 or type(poda2) is not bool or poda2 and not poda):
        raise ValueError('Cabeça draft U6 exige o mixer final em M=B (1..8) linhas e faixa bool (grade/p4 bool, só com '
                         'faixa e exclusivos; poda só com p4)')
    if type(vocab) is not int or vocab and not p4:  # DRAFT-NUM: vocabulário reduzido só nas faixas P4 (core --draft-vocab)
        raise ValueError('Cabeça draft com vocabulário reduzido exige V int e as faixas P4')
    lm, lm_escala = lm_head_pesos(buf)
    if poda:
        ids = buf(prefixo, 'draft_ids', (m,), 'saida', 'i32')
        interm = lambda n, f, d: buf(prefixo, n, f, 'intermediario', d)  # noqa: E731
        pesos = tuple(buf('lm_head', n, f, 'peso', d) for n, f, d in PESOS_PODA)
        head, argmax = emitir_cabeca_poda(c, prefixo + '.lm_head', mixed, lm, pesos, ids, m=m, buf=interm, poda2=poda2,
                                          vocab=vocab)
        return {'head': head, 'argmax': argmax, 'saida': ids.id, 'logits': None, 'cabeca_draft': True,
                'cabeca_faixa': True, 'cabeca_faixa_p4': True, 'cabeca_poda': True, **({'cabeca_poda2': True} if poda2 else {}),
                **({'cabeca_vocab': vocab} if vocab else {})}
    logits = buf(prefixo, 'logits', (m, VOCAB))
    ids = buf(prefixo, 'draft_ids', (m,), 'saida', 'i32')
    interm = lambda n, f, d: buf(prefixo, n, f, 'intermediario', d)  # noqa: E731
    if faixa:
        head, argmax = emitir_head_faixa(c, prefixo + '.lm_head', mixed, lm, logits, ids, m=m, buf=interm,
                                         largura=FAIXA_P4 if p4 else FAIXA_GRADE if grade else TILE_ARGMAX, vocab=vocab,
                                         escala=lm_escala)
        return {'head': head, 'argmax': argmax, 'saida': ids.id, 'logits': logits.id, 'cabeca_draft': True,
                'cabeca_faixa': True, **({'cabeca_faixa_grade': True} if grade else {}),
                **({'cabeca_faixa_p4': True} if p4 else {}), **({'cabeca_vocab': vocab} if vocab else {})}
    return {'head': emitir_head(c, prefixo + '.lm_head', mixed, lm, logits, m=m),
            'argmax': emitir_argmax(c, prefixo + '.argmax', logits, ids, m=m, buf=interm),
            'saida': ids.id, 'logits': logits.id, 'cabeca_draft': True}


def lm_emb(buf):
    """Tabela de embedding target (compartilhada pelo draft; o checkpoint não tem mtp.embed).

    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @return: Buffer [VOCAB][HIDDEN]: BF16 nos CDNA; INT8 por linha (binding FP8 de 1 B) no gfx1151
    @llmdoc PORTE-395 (A2, STUBS §9.serve): no gfx1151 a tabela é a do banco INT8 por canal do host
        (`global.embed_tokens.peso`), lida com a escala de `escala_emb`.
    """
    if _ALVO_P4 != 'gfx1151':
        return buf('model.embed_tokens', 'weight', (VOCAB, HIDDEN), 'peso')
    return buf('model.embed_tokens', 'weight', (VOCAB, HIDDEN), 'peso', 'fp8')


def escala_emb(buf):
    """Escala F32 por linha da tabela de embedding INT8 do gfx1151.

    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @return: Buffer F32 [VOCAB] no gfx1151; None nos CDNA (tabela BF16, forma de 3 acessos)
    """
    if _ALVO_P4 != 'gfx1151':
        return None
    return buf('model.embed_tokens', 'weight_scale', (VOCAB,), 'peso', 'f32')


def lm_head_pesos(buf):
    """Peso do lm_head e, no gfx1151, a escala F32 por canal da forma W8A16 da faixa P4.

    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @return: (peso [VOCAB][HIDDEN], escala [VOCAB] ou None): BF16 e None nos CDNA; INT8 por canal (binding FP8) e
        escala F32 no gfx1151
    @llmdoc O nome `lm_head.weight` é o mesmo nos dois casos (o draft compartilha o lm_head do target).
    """
    if _ALVO_P4 != 'gfx1151':
        return buf('lm_head', 'weight', (VOCAB, HIDDEN), 'peso'), None
    return (buf('lm_head', 'weight', (VOCAB, HIDDEN), 'peso', 'fp8'),
            buf('lm_head', 'weight_scale', (VOCAB,), 'peso', 'f32'))



def grafo_passo_u6(*, requests, tokens_request=4, passos_draft=None, camadas_gdn=None, validar_estrutura=True,
                   produtor_bloco_draft=None, **plano_gdn):
    """Lista de um passo de decode: embedding → 48 camadas (U2/U3/U3b; QSA/MoE externos)
    → mixer final → lm_head → argmax → [MTP: verificação → 3 passadas draft encadeadas].

    O draft HC do grafo_hc_48 (draft=True, M único) não serve ao MTP real (passada 0 em M=B·T,
    mixer/head em B): o draft é emitido aqui por passada, com pesos compartilhados.
    R33: delega ao gerador único do passo (passo_composto_r33_mi300.grafo_passo_composto, saida=True);
    produtor_bloco_draft(c, alvo, mixed, buf, m, *, passada, prefixo).
    """
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto
    return grafo_passo_composto(requests=requests, tokens_request=tokens_request, saida=True,
                                passos_draft=passos_draft, camadas_gdn=camadas_gdn,
                                produtor_bloco_draft=produtor_bloco_draft, validar_estrutura=validar_estrutura,
                                prova='passo-u6-saida-mtp', limites=LIMITES_U6,
                                metadados={'limites_u6': LIMITES_U6}, **plano_gdn)


def contar_corpos_u6(graph):
    from grafo.abi import Parametro  # noqa: F401  (contrato documental)
    r = {}
    for t in graph.tarefas:
        k = t.parametros.get('CORPO', 0)
        if k in CORPOS_U6:
            r[k] = r.get(k, 0) + 1
    return r


def lancamentos_por_passo_u6():
    """Lançamentos de GPU por passo de decode MTP3 (leitura estática dos owners; sem medição).

    ATOM hoje (mapa §1 do relatório U6): 1 replay de hipGraph target + sampler/rejeição eager
    + 3 forwards eager do draft (dezenas de kernels cada) + metadados eager antes do grafo.
    """
    return {
        'ATOM_original': {'grafo_target': 1, 'sampler_rejeicao_eager': '≈5 (2 index_select, 2 topk_select, kernel '
                          'rejeição) + gather/sub', 'draft_eager': '3 forwards completos (sem DraftGraph: MRoPE)',
                          'pre_grafo_eager': 'H2D agrupados, fill_deferred_decode_ids, index_select, fill/escritas '
                          'num_accepted, replayssm_commit, qsa_compressed_slots, PAD'},
        'U3_GDN': {'children_persistentes': 64, 'nota': '61 target (12 QSA + 48 MoE + PLE) + 3 draft HC'},
        'apos_U2_U3_U3b_U4_U5_U6': {
            'persistentes_por_passo': 1,
            'conteudo': 'embedding → 48 camadas → mixer → lm_head → argmax → verificação → draft 3 passadas',
            'fora_do_persistente': ['metadados do host antes do lançamento (H2D posições/slot_mapping/context_lens, '
                                    'fill_deferred_decode_ids, replayssm_commit, num_accepted) — dependem do aceite '
                                    'n-1 no host (sync 1 do ModelRunner)',
                                    'metadados QSA do draft entre passadas (qsa_draft_decode_metadata/kv_indices/'
                                    'flydsl) — devem virar tarefas U4 lendo num_bonus da lista',
                                    'D2H assíncrono de tokens/num_bonus/draft_token_ids',
                                    'transposição draft_token_ids [3,B]→[B,3] (ou fill_deferred lendo [3,B])']},
        'nota': 'contagem estática; latência/ocupação só por medição GPU'}
