"""U4-QSA: camada QSA de decode inteira na mesma lista persistente do HC U2 + GDN U3.

Por camada full (3, 7, ..., 47) e, opcionalmente, a atenção do draft (camada lógica 48),
entre o mix HC(attn) e o combine HC, na ordem de `Qwen4ExpAttention.forward` (ATOM922):

  qkv_proj (CORPO20) → DualRMS q/k (CORPO21) → MRoPE q/k (CORPO23) → store K/V (CORPO24)
  index_qk_proj (CORPO20) → norma indexer q (CORPO22) → MRoPE index q (CORPO23)
  → store raw_key (CORPO25) → pooling (CORPO26) → norma indexer k (CORPO22) → MRoPE pooled
  (CORPO23) → store compressed_key (CORPO25) → seletor score/top-k (CORPO27)
  → GQA esparsa paginada + split-KV/reducer (CORPO28) → sigmoid_mul (CORPO29)
  → o_proj (CORPO20) → `<alias attn>.bloco.saida` (M×2560 BF16) consumido pelo HC_INJETAR.

Cada CORPO monta a mesma Entrada ABI do caller de produção (atom_bridge.h) e chama o mesmo
corpo __device__ (persistente.hip): reorganização de lançamento, sem mudança numérica
pretendida. Pools K/V/raw/compressed são ESTADO (acesso indireto por slot declara o pool
inteiro; versões por dependência direta, como o pool conv U3). Controles vivos (slots,
tabela, token_to_req, posições, seq_lens) são entradas readonly lidas na GPU pelos corpos.
Sem GPU/Torch: só descritores, contagens e auditoria.
Gfx1151 (PORTE-395): camada QSA W8A16 da §9.qsahc (PORTE-GFX1151-STUBS.md), toda no CORPO 37, com a entrada
fundida F32 e a saída do o_proj F32 (plano_qsa_w8a16_395, _emitir_camada_qsa_w8a16_395); o GEMV W8A16
(gemv_w8a16_395) é o mesmo do HC W8A16.

@package napkin.programas.gerador.runtime
@llmdoc Responsabilidades: planos QSA por alvo (plano_qsa_u4 do MI300, plano_qsa_w8a16_395 do gfx1151), controles,
    emissão da camada (emitir_camada_qsa) e conferência da lista U4 (`conferir_lista_u4`: regra U3 mais os pools QSA).
    Os programas dos alvos CDNA não mudam com o gfx1151.
"""
import struct

from grafo.abi import (CORPO_QSA_ATENCAO, CORPO_QSA_ATENCAO_REDUZIR, CORPO_QSA_ATENCAO_SPLIT, CORPO_QSA_CACHE_INDICE,
                       CORPO_QSA_SELETOR_SCORE, CORPO_QSA_DRAFT_METADADOS, CORPO_QSA_NORMA_ROPE,
                       CORPO_QSA_POOLING_PREPARADO,
                       CORPO_QSA_DRAFT_POSICOES, CORPO_QSA_GATE, CORPO_QSA_KV, CORPO_QSA_NORMA,
                       CORPO_QSA_NORMA_INDEXER, CORPO_QSA_POOLING, CORPO_QSA_PROJECAO_BF16, CORPO_QSA_ROPE,
                       CORPO_QSA_SELETOR)

from modelo.dimensoes_modelo import dimensao

_INTERVALO_ATENCAO, _CAMADAS = dimensao('INTERVALO_ATENCAO'), dimensao('CAMADAS')
CAMADAS_QSA = tuple(range(_INTERVALO_ATENCAO - 1, _CAMADAS, _INTERVALO_ATENCAO))
QSA = dict(HQ=dimensao('ATENCAO_CABECAS_Q'), HKV=dimensao('ATENCAO_CABECAS_KV'), D=dimensao('ATENCAO_DIM_CABECA'),
           QKV=dimensao('ATENCAO_DESLOCAMENTO_INDEXADOR'), IDX=dimensao('INDEXADOR_LINHAS'),
           HI=dimensao('INDEXADOR_CABECAS'), DI=dimensao('INDEXADOR_DIM_CABECA'), HIDDEN=dimensao('OCULTO'),
           O=dimensao('ATENCAO_DIM'), PAGINA=16, RATIO=4, PAGINA_COMPRIMIDA=4, BUDGET=2048, ROTARY=64)
# Offsets do qkv de-intercalado pelo QKVGParallelLinear: [gate | q | k | v].
QKV_GATE, QKV_Q, QKV_K, QKV_V = (0, dimensao('ATENCAO_DIM'), dimensao('ATENCAO_LINHAS_Q_PORTA'),
                                 dimensao('ATENCAO_DESLOCAMENTO_V'))
EPS_BITS = struct.unpack('<I', struct.pack('<f', 1e-6))[0]
ESCALA_BITS = struct.unpack('<I', struct.pack('<f', 256 ** -0.5))[0]  # 0x3d800000
FAMILIAS_ATENCAO_ORIGINAL = ((64, 64), (64, 32), (32, 32), (16, 32))

LIMITES_U4 = {
    'etapa': 'U4-QSA-camada-inteira-lista-unica',
    'inclui': ['12 camadas QSA target (3,7,...,47) e, com draft_qsa=True, a atenção do draft (camada lógica 48)',
               'projeções BF16 policy0 (qkv 13312x2560, index_qk 640x2560, o 2560x6144) pelo corpo de '
               'qsa_projecao_atom (árvores Original M1/M4/M8; genérico nas demais M) — CORPO20',
               'DualRMS q/k op2 (árvore Triton) — CORPO21; normas indexer op7 (truncada) — CORPO22',
               'MRoPE q/k, index q e pooled k (qsa_rope_atom) — CORPO23',
               'stores K/V (op5), raw_key e compressed_key (qsa_cache_bf16_atom) — CORPO24/25',
               'pooling ratio4 (op1) — CORPO26; seletor score /sqrt(di) + radix (qsa_score_select_atom) — CORPO27',
               'GQA esparsa paginada n2051 split64/QK/PV MFMA com configuração Original (op3) — CORPO28',
               'sigmoid_mul (op4) — CORPO29'],
    'fronteiras_externas': {
        'MoE': 'bloco mlp das 48 camadas e do draft: `<alias>.bloco.saida` entrada readonly — U5',
        'PLE': 'camada 1 (antes do HC attn) fora da lista',
        'saida': 'norma final/lm_head/argmax/controle MTP fora',
        'commit': 'slots/tabelas/posições vêm do ModelRunner Original (entradas readonly)'},
    'u4b': 'metadados QSA do draft MTP entre as passadas (CORPO30 posições da passada 0, CORPO31 '
           '_draft_decode_metadata das passadas k>=1) lendo mtp.num_bonus do CORPO64; só com a saída U6',
    'fora_do_u4': ['projeção PTPC policy2 (CORPO32..39 reservado; exige status zerado por tile ou '
                   'CORPO4 com formas QSA)', 'rope_position_cache multimodal (op6)',
                   'captura dinâmica flags=1 (o planner reescreve opcodes QSA; recusada no HOST)'],
    'formas': 'decode B1-8 x T1/T4 (M=B*T<=32), GQA 24/2/256, indexer 4x128, página 16, ratio 4, budget 2048',
    'estado': 'k_cache, v_cache, raw_key_cache, compressed_key_cache: pool inteiro por acesso indireto; '
              'writer (store) e leitores (pooling/seletor/atenção) ordenados por dependência direta',
    'reuso_arena': False, 'writer_unico_ativacoes': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}

_DTYPES_TABELA = ('f32', 'bf16')
PAGINAS_MAXIMO = (1 << 18) - 1  # espelho de QSA_PAGINAS_MAXIMO (native/<alvo>/atom_bridge.h): P·16·2·256 < 2^31


def plano_qsa_u4(*, requests, tokens_request, paginas, colunas, max_seq_len, rope_posicoes, rope_tabela,
                 mrope_secoes, mrope_interleaved, posicoes_eixos, posicoes_passo=None, kv_splits=0, block_n=0,
                 norma_peso='bf16', indexer_norma='op7', atencao_split=False, seletor_score_tarefas=False,
                 fusoes=False, score_intercalado=False, indexer_primeiro=False, gate_fundido=False,
                 qkv_apos_indexer=False, qkv_apos_raw=False, qkv_gate_apos_pooling=False, seletor_partes=0,
                 pooling_unico=False):
    """Parâmetros do caller (do frame/owner Original), sem defaults inventados para a forma viva.

    paginas/colunas: pools e block_tables; max_seq_len: bucket HOST do seletor (largura_selector);
    rope_*: rotary.cos_cache (linhas, dtype), mrope_section/interleaved; posicoes_eixos: 1 ([M]) ou 3
    ([3,passo], passo=positions.stride(0)>=M); block_tables contígua (stride0 == colunas); kv_splits/block_n: KV_SPLITS/BLOCK_N da atenção Original do mesmo M (n2051).
    """
    from runtime.qsa_atom_emprestada_mi300 import largura_selector
    ints = (requests, tokens_request, paginas, colunas, max_seq_len, rope_posicoes, posicoes_eixos, kv_splits, block_n)
    if any(type(x) is not int for x in ints) or type(mrope_interleaved) is not bool:
        raise ValueError('Plano QSA U4 exige inteiros/bool literais')
    B, T = requests, tokens_request
    from runtime.recorte_grid import m_maximo
    mmax = m_maximo()
    # PORTE-395 (gfx1151, teto 64): o prefill em bloco é uma requisição com T tokens (atenção causal das T linhas).
    t_ok = (1, 4) if mmax == 32 else tuple(range(1, mmax + 1))
    if not 1 <= B <= 8 or T not in t_ok or B * T > mmax:
        raise ValueError('QSA U4 admite B1-8 x T1/T4 (M<=32); gfx1151: T e M até 64')
    # Páginas <= PAGINAS_MAXIMO: o mesmo teto dos validadores nativos (atom_bridge.h QSA_PAGINAS_MAXIMO, nos três
    # validadores qsa_operacao/qsa_cache/qsa_configuracao_valida). BINDER-ROCM101: o campeão rocm101 na util 0.95 tem
    # 170 758 páginas (antes o teto era 131 072: smoke11 DESCRITOR_INVALIDO no store.kv).
    if not 1 <= paginas <= PAGINAS_MAXIMO or not 1 <= colunas <= 131072 or not 1 <= rope_posicoes <= 1048576:
        raise ValueError('Páginas/colunas/posições RoPE fora da ABI')
    if rope_tabela not in _DTYPES_TABELA or norma_peso not in ('bf16', 'f32') or indexer_norma not in ('op7', 'op2'):
        raise ValueError('dtype da tabela RoPE, peso de norma ou norma indexer fora do contrato')
    if posicoes_eixos not in (1, 3):
        raise ValueError('Posições RoPE [M] ou [3,passo]')
    passo = B * T if posicoes_passo is None else posicoes_passo
    if type(passo) is not int or not B * T <= passo <= 0xffffffff or (posicoes_eixos == 1 and passo != B * T):
        raise ValueError('Passo das posições RoPE [3,passo] exige passo>=M (1D: passo==M)')
    secoes = (32, 0, 0) if mrope_secoes is None else tuple(mrope_secoes)
    if len(secoes) != 3 or any(type(x) is not int or not 0 <= x <= 32 for x in secoes) or sum(secoes) != 32:
        raise ValueError('mrope_section deve somar 32 (rotary64)')
    grupos, largura = largura_selector(colunas, QSA['PAGINA_COMPRIMIDA'], max_seq_len=max_seq_len,
                                       budget=QSA['BUDGET'], ratio=QSA['RATIO'])
    if grupos > 32768:
        raise ValueError('Capacidade score QSA excede contexto131072')
    from runtime.recorte_grid import recorte_do_alvo
    if largura == 2051:
        rc = recorte_do_alvo()
        if rc is not None:
            # PORTE-395: sem paridade de bits com o Original (decisão 3), a partição do KV é a do recorte pelo grid.
            if (kv_splits, block_n) != particao_atencao_recorte(B * T, largura, rc['qsa_split']):
                raise ValueError('Atenção n2051 no alvo com recorte exige a partição particao_atencao_recorte')
        elif (kv_splits, block_n) not in FAMILIAS_ATENCAO_ORIGINAL:
            raise ValueError('Atenção n2051 exige (kv_splits, block_n) da configuração Original')
    elif kv_splits or block_n:
        raise ValueError('Configuração Original só existe no ramo n2051')
    # R69b: atenção em tarefas (linha, cabeça KV, partição) + redutor; só no ramo n2051 da configuração Original
    # (nas demais larguras a emissão por (linha, cabeça) do CORPO 28 continua). Ausente = lista/SHA de antes.
    if type(atencao_split) is not bool:
        raise ValueError('atencao_split exige bool literal')
    extra = {'atencao_split': True} if atencao_split and largura == 2051 else {}
    # R69c: score do seletor em tarefas por faixa de SCORE_FAIXA grupos (CORPO 34) + CORPO 27 só seleção.
    if type(seletor_score_tarefas) is not bool:
        raise ValueError('seletor_score_tarefas exige bool literal')
    if seletor_score_tarefas:
        extra['seletor_score_tarefas'] = True
    # P3-QSA (core --p3-qsa): as tarefas de score da linha (as mesmas NT = ceil(grupos/SCORE_FAIXA)) recebem faixas
    # de SCORE_INTERCALADO_BLOCO grupos intercaladas em passo NT*bloco, em vez de uma faixa contígua de SCORE_FAIXA:
    # qualquer contexto se divide por igual entre as NT tarefas. Mesmos scores por grupo. Ausente = lista/SHA de antes.
    if type(score_intercalado) is not bool or (score_intercalado and not seletor_score_tarefas):
        raise ValueError('score_intercalado exige bool literal e seletor_score_tarefas')
    if score_intercalado:
        extra['score_intercalado'] = True
    # P3-QSA: projeção do indexer emitida antes da qkv_proj (ordem da fila). Ausente = lista/SHA de antes.
    if type(indexer_primeiro) is not bool:
        raise ValueError('indexer_primeiro exige bool literal')
    if indexer_primeiro:
        extra['indexer_primeiro'] = True
    # PROF-GEMM: a projeção do indexer (caminho crítico) disputava a banda com as 832 tiles da qkv_proj (folga até a
    # atenção) e levava ~40-50 us contra ~2 us isolada. Com a aresta, a tile j da qkv_proj depende da tile j%40 do
    # indexer: o indexer roda sozinho e a qkv entra logo depois. Só na lista (mesmas tarefas e contas). Ausente = lista/SHA de antes.
    if type(qkv_apos_indexer) is not bool or (qkv_apos_indexer and not indexer_primeiro):
        raise ValueError('qkv_apos_indexer exige bool literal e indexer_primeiro')
    if qkv_apos_indexer:
        extra['qkv_apos_indexer'] = True
    # P5-ESPERA-POOLING: com o qi, as 832 tiles da qkv_proj ficam prontas à medida que as tiles do indexer terminam e
    # entram na fila FIFO principal antes do pooling_preparado (pronto só depois do store.raw). O pooling (que lê só o
    # raw_key_cache do store.raw e controles; nenhuma aresta de dado com a qkv) esperava ~25 us na fila atrás delas.
    # Com qkv_apos_raw, a âncora de ordem da qkv passa a ser o store.raw: o store.raw é emitido logo após a projeção do
    # indexer (mesmos acessos) e cada tile da qkv_proj depende dele; o store.raw publica o pooling (nível de baixo
    # maior, 1ª rodada do CSR com --p3-ordem-filhos) junto com as tiles. Só na lista. Ausente = lista/SHA de antes.
    if type(qkv_apos_raw) is not bool or (qkv_apos_raw and not qkv_apos_indexer):
        raise ValueError('qkv_apos_raw exige bool literal e qkv_apos_indexer')
    if qkv_apos_raw:
        extra['qkv_apos_raw'] = True
    # P5-ESPERA-POOLING 2 (D-P5-6): com qkv_apos_raw o pooling roda junto com a 1ª onda das 832 tiles da qkv e o corpo
    # dele vai de ~30 para ~50 us (disputa de banda). As 384 tiles do gate (colunas 0..6143) só são lidas pelos
    # redutores da atenção, muito depois; com qkv_gate_apos_pooling elas são emitidas depois do pooling e a tile j do
    # gate depende do pooling da linha j%M (só ordem). Q/K/V (448 tiles) seguem ancoradas no store.raw. Só na lista.
    if type(qkv_gate_apos_pooling) is not bool or (qkv_gate_apos_pooling and not (qkv_apos_raw and fusoes)):
        raise ValueError('qkv_gate_apos_pooling exige bool literal, qkv_apos_raw e fusoes')
    if qkv_gate_apos_pooling:
        extra['qkv_gate_apos_pooling'] = True
    # P3-QSA (core --p3-qsa): gate da linha (CORPO 29) fundido nos redutores da atenção split (CORPO 33).
    if type(gate_fundido) is not bool or (gate_fundido and not extra.get('atencao_split')):
        raise ValueError('gate_fundido exige bool literal e a atenção split (n2051)')
    if gate_fundido:
        extra['gate_fundido'] = True
    # R82: CORPOS 35/36 (pooling -> norma K -> RoPE pooled; norma -> RoPE por cabeça). Ausente = lista/SHA de antes.
    if type(fusoes) is not bool:
        raise ValueError('fusoes exige bool literal')
    if fusoes:
        extra['fusoes'] = True
    # ALARGA-SEL (core --alarga-sel): o seletor (CORPO 27) de cada linha em P tarefas irmãs; cada uma refaz a mesma
    # seleção e grava só a sua faixa estática de ids/out (faixas_seletor). Só com os scores em tarefas (ENTRADA_ISOLADA)
    # e largura 2051 (faixas >= 512 posições); com largura menor (contexto curto: o radix nem roda) o seletor fica
    # inteiro. Ausente/0 = lista/SHA de antes.
    if type(seletor_partes) is not int or seletor_partes not in (0,) + SELETOR_PARTES:
        raise ValueError('seletor_partes exige int literal 0 ou %s' % '/'.join(map(str, SELETOR_PARTES)))
    if seletor_partes and not seletor_score_tarefas:
        raise ValueError('seletor_partes exige seletor_score_tarefas')
    if seletor_partes and largura == 2051:
        extra['seletor_partes'] = seletor_partes
    # ALARGA-POOL (CORPO 35 com 19+M acessos, core --qsa-pooling-unico): store.raw + pooling das M linhas + store.comprimido numa tarefa.
    # Ausente = lista/SHA de antes.
    if type(pooling_unico) is not bool or (pooling_unico and (not fusoes or qkv_apos_raw or indexer_norma != 'op7')):
        raise ValueError('pooling_unico exige bool literal, fusoes e norma op7, sem qkv_apos_raw')
    if pooling_unico:
        extra['pooling_unico'] = True
    return dict(B=B, T=T, M=B * T, paginas=paginas, colunas=colunas, max_seq_len=max_seq_len,
                grupos=grupos, largura=largura, rope_posicoes=rope_posicoes, rope_tabela=rope_tabela,
                mrope=mrope_secoes is not None, secoes=secoes, interleaved=mrope_interleaved,
                posicoes_eixos=posicoes_eixos, posicoes_passo=passo, kv_splits=kv_splits, block_n=block_n,
                norma_peso=norma_peso, indexer_norma=indexer_norma, **QSA, **extra)


def tarefas_qsa_por_camada(p):
    """Contagem estática por camada QSA (sem FIM)."""
    M, b16 = p['M'], (p['M'] + 15) // 16
    r = {'GEMM_qkv': 832 * b16, 'GEMM_index_qk': 40 * b16, 'NORMA_dual': 26 * M, 'ROPE_qk': M, 'STORE_kv': 1,
         'NORMA_index_q': 4 * M, 'ROPE_index_q': M, 'STORE_raw': 1, 'POOLING': M, 'NORMA_pooled': M,
         'ROPE_pooled': M, 'STORE_comprimido': 1, 'SELETOR': M, 'ATENCAO': 24 * M, 'GATE': M,
         'GEMM_o': 160 * b16}
    if p.get('atencao_split'):
        r['ATENCAO'] = 2 * M * particoes_split(p) + 24 * M  # R69b: partições (linha, cabeça KV) + redutores
        if p.get('gate_fundido'):
            r['GATE'] = 0  # P3-QSA: gate no redutor
    if p.get('seletor_score_tarefas'):
        r['SELETOR'] = M + M * -(-p['grupos'] // SCORE_FAIXA)  # R69c: faixas de score + seleção
    if p.get('seletor_partes'):
        r['SELETOR'] += M * (p['seletor_partes'] - 1)  # ALARGA-SEL: partes da seleção
    if p.get('fusoes'):  # R82: norma+RoPE por cabeça (Q/K e query do indexer); pooling+norma+RoPE por linha
        r['NORMA_dual'], r['ROPE_qk'], r['NORMA_index_q'], r['ROPE_index_q'] = 26 * M, 0, 4 * M, 0
        r['POOLING'], r['NORMA_pooled'], r['ROPE_pooled'] = M, 0, 0
        if p.get('pooling_unico'):  # ALARGA-POOL: store.raw + pooling das M linhas + store.comprimido numa tarefa
            r['STORE_raw'], r['POOLING'], r['STORE_comprimido'] = 0, 1, 0
    r['total'] = sum(r.values())
    return r


SCORE_FAIXA = 512  # R69c: grupos comprimidos por tarefa CORPO 34
SELETOR_PARTES = (2, 3, 4)  # ALARGA-SEL: partes por linha (faixa >= 512 posições de 2051)
SELETOR_PARTES_SERVING = 4  # ALARGA-SEL: partes do serving (spec qsa.tarefas_p3.seletor_largo)


def faixas_seletor(largura, ratio, partes):
    """ALARGA-SEL: [(p0, q)] das partes da linha (native/<alvo>/seletor_largo.h alarga_sel_faixa): unidades de ratio posições,
    parte j com [floor(j*U/P), floor((j+1)*U/P)) de U = ceil(largura/ratio), cortada na largura."""
    u = -(-largura // ratio)
    r = []
    for j in range(partes):
        u0, u1 = u * j // partes, u * (j + 1) // partes
        p0, p1 = u0 * ratio, min(u1 * ratio, largura)
        r.append((p0, p1 - p0))
    return r
SCORE_INTERCALADO_BLOCO = 64  # P3-QSA: grupos por faixa intercalada (CORPO 34 com 6+R acessos, R <= 8)


def faixas_score_intercalado(G, j):
    """P3-QSA: [(início, n)] da tarefa j de score da linha (NT = ceil(G/SCORE_FAIXA) tarefas, passo NT*bloco)."""
    nt = -(-G // SCORE_FAIXA)
    passo = nt * SCORE_INTERCALADO_BLOCO
    return [(k, min(SCORE_INTERCALADO_BLOCO, G - k)) for k in range(j * SCORE_INTERCALADO_BLOCO, G, passo)]


def particao_atencao_recorte(m, largura, cfg, *, grid=None):
    """(kv_splits, block_n) da atenção split no alvo com recorte: o maior número de partições S com 2 x M x S tarefas
    (linha, cabeça KV, partição) dentro de ondas x grid.

    @param m: linhas (tokens) da camada
    @param largura: tokens selecionados (2051 no ramo split)
    @param cfg: entrada 'qsa_split' da tabela de recorte ({'ondas', 'block_n'})
    @param grid: grid persistente (None = AlvoGpu.grid_programa)
    @return: (kv_splits, block_n)
    @llmdoc Mesma conta de particoes_split (part = ceil(n/(splits x bn)) x bn); desempate pelo menor kv_splits. Quando
        nem S = 1 cabe (prefill: 2 x M > ondas x grid), fica S = 1 (uma tarefa por linha e cabeça KV, sem split). [E] sem
        medida: a F3-QSAHC mede a atenção parcial por blocos e a redução em ordem fixa.
    """
    from runtime.recorte_grid import grid_do_recorte, tarefas_por_onda
    n = tarefas_por_onda(grid_do_recorte() if grid is None else grid, cfg['ondas'])
    melhor, minimo = None, None
    for bn in cfg['block_n']:
        for splits in range(1, 65):
            part = -(-largura // (splits * bn)) * bn
            s = -(-largura // part)
            if 2 * m * s <= n and (melhor is None or s > melhor[0]):
                melhor = (s, splits, bn)
            if minimo is None or s < minimo[0]:
                minimo = (s, splits, bn)
    escolha = melhor or minimo
    return escolha[1], escolha[2]


def particoes_split(p):
    """R69b: partições ativas do Original (mesma conta do CORPO 28: part=ceil(n/(splits*bn))*bn)."""
    n, splits, bn = p['largura'], p['kv_splits'], p['block_n']
    part = -(-n // (splits * bn)) * bn
    return -(-n // part)


def controles_qsa(c, modelo, p):
    """Controles vivos do forward (um conjunto por modelo target/draft), readonly.

    @param c: construtor do grafo
    @param modelo: 'target' | 'draft'
    @param p: plano QSA
    @return: dict de buffers de controle
    @llmdoc PORTE-395: na forma W8A16 do gfx1151, comprimentos e tabela de páginas (controles_qsa_w8a16_395).
    """
    if p.get('forma') == FORMA_QSA_W8A16_395:
        return controles_qsa_w8a16_395(c, modelo, p)
    B, M = p['B'], p['M']
    b = lambda nome, forma, dtype: c.buffer('%s.qsa.%s' % (modelo, nome), forma, dtype, 'entrada')
    return {'slot_mapping': b('slot_mapping', (M,), 'i64'), 'block_tables': b('block_tables', (B, p['colunas']), 'i32'),
            'token_to_req': b('token_to_req', (M,), 'i32'), 'logical_positions': b('logical_positions', (M,), 'i64'),
            'compressed_slot_mapping': b('compressed_slot_mapping', (M,), 'i64'), 'seq_lens': b('seq_lens', (B,), 'i32'),
            'positions': b('positions', (M,) if p['posicoes_eixos'] == 1 else (3, p['posicoes_passo']), 'i64')}


def tarefas_qsa_draft_u4b(B, passos_draft):
    """Contagem estática das tarefas U4b por passo MTP: B (CORPO30) + B por passada k>=1 (CORPO31)."""
    if type(B) is not int or type(passos_draft) is not int or not 1 <= B <= 8 or passos_draft < 1:
        raise ValueError('U4b exige B1-8 e ao menos uma passada draft')
    return {'POSICOES_P0': B, 'METADADOS': B * (passos_draft - 1), 'total': B * passos_draft}


def requisicoes_reais_qsa_draft(c):
    """scheduled_bs do passo (REAL de _draft_decode_metadata): entrada I32 [1] do host, readonly.

    No ATOM o draft MRoPE roda com running_bs == scheduled_bs (sem DraftGraph); na lista as B
    linhas do bucket incluem PAD (b >= reais): comprimento 0, posição -1, request -1, slot -1.
    """
    return c.buffer('draft.qsa.requisicoes_reais', (1,), 'i32', 'entrada')


def _eixos_posicoes(pos, m):
    """(E, passo) de um buffer de posições I64 [m] ou [3, passo] (passo >= m)."""
    if pos.dtype != 'i64' or pos.forma not in ((m,),) and (len(pos.forma) != 2 or pos.forma[0] != 3
                                                        or pos.forma[1] < m):
        raise ValueError('Posições QSA U4b exigem I64 [M] ou [3, passo>=M]')
    return (1, m) if len(pos.forma) == 1 else (3, pos.forma[1])


def controles_qsa_draft_p0(c, p, ctl_target, *, T):
    """U4b, passada 0 do draft: os controles do target (o EagleProposer reusa o attn_metadata do
    target até _enter_decode_metadata, eagle_proposer.py:472-560) e positions = target + 1
    (eagle_proposer.py:651), calculadas na lista pelo CORPO30 (uma tarefa por request).
    """
    from grafo.descritores import Acesso, Modo, Opcode
    B, M = p['B'], p['M']
    if M != B * T or p['T'] != T or ctl_target['block_tables'].forma != (B, p['colunas'])             or ctl_target['slot_mapping'].forma != (M,):
        raise ValueError('Passada 0 U4b exige o plano do target (M=B*T, mesmas colunas)')
    E, passo = _eixos_posicoes(ctl_target['positions'], M)
    if E != p['posicoes_eixos'] or p['posicoes_passo'] != M:
        raise ValueError('Passada 0 U4b: posições do draft contíguas [E, M] com os eixos do target')
    pos = c.buffer('draft::p0::draft.qsa.positions', (3, M) if E == 3 else (M,), 'i64', 'intermediario')
    src = ctl_target['positions']
    for b in range(B):
        c.tarefa('draft::p0::draft.qsa.posicoes.req%d' % b, Opcode.COPIAR, requisicao=b, quantidade=T,
                 acessos=tuple(Acesso(src.id, Modo.LER, e * passo + b * T, T) for e in range(E))
                 + tuple(Acesso(pos.id, Modo.GRAVAR, e * M + b * T, T) for e in range(E)),
                 parametros={'M': M, 'TAMANHO': T, 'PARTES': E, 'CORPO': CORPO_QSA_DRAFT_POSICOES})
    return dict(ctl_target, positions=pos)


def controles_qsa_draft_passada(c, p, *, passada, ctl_anterior, num_bonus, reais, T):
    """U4b, passada k>=1: porta de _advance_decode_metadata + prepare_mtp_decode +
    _draft_decode_metadata (qwen4_exp_attn.py:635-683, ops/qsa.py:89-121) por request (CORPO31).

    passada 1 (K=T): comprimento = seq_lens_target + 1 - (T-1-num_bonus); posições = pos0[âncora] + 1;
    passadas seguintes (K=0): comprimento = anterior + 1; posições = anteriores + 1.
    A tabela de páginas é a do target (block_tables[:running_bs]); os demais controles são
    intermediários da passada (writer único), lidos pelos corpos QSA com RAW direto.
    """
    from grafo.descritores import Acesso, Modo, Opcode
    B, M = p['B'], p['M']
    if type(passada) is not int or passada < 1 or M != B or p['T'] != 1:
        raise ValueError('Passada U4b k>=1 exige plano M=B (T=1)')
    tabela = ctl_anterior['block_tables']
    if tabela.forma != (B, p['colunas']) or num_bonus.forma != (B,) or num_bonus.dtype != 'i32' \
            or reais.forma != (1,) or reais.dtype != 'i32' or reais.categoria != 'entrada':
        raise ValueError('Passada U4b: tabela/num_bonus/requests reais divergentes')
    K = T if passada == 1 else 0
    w = K or 1
    E, _ = _eixos_posicoes(ctl_anterior['positions'], B * w)
    if E != p['posicoes_eixos'] or p['posicoes_passo'] != M or ctl_anterior['positions'].elementos != E * B * w:
        raise ValueError('Passada U4b: posições anteriores contíguas [E, B*K] e eixos do plano')
    nome = lambda n: 'draft::p%d::draft.qsa.%s' % (passada, n)
    novo = {'seq_lens': c.buffer(nome('seq_lens'), (B,), 'i32', 'intermediario'),
            'logical_positions': c.buffer(nome('logical_positions'), (B,), 'i64', 'intermediario'),
            'token_to_req': c.buffer(nome('token_to_req'), (B,), 'i32', 'intermediario'),
            'slot_mapping': c.buffer(nome('slot_mapping'), (B,), 'i64', 'intermediario'),
            'compressed_slot_mapping': c.buffer(nome('compressed_slot_mapping'), (B,), 'i64', 'intermediario'),
            'positions': c.buffer(nome('positions'), (3, B) if E == 3 else (B,), 'i64', 'intermediario')}
    cols = p['colunas']
    for b in range(B):
        acc = [Acesso(ctl_anterior['seq_lens'].id, Modo.LER, b, 1), Acesso(reais.id, Modo.LER, 0, 1),
               Acesso(tabela.id, Modo.LER, b * cols, cols)]
        acc += [Acesso(ctl_anterior['positions'].id, Modo.LER, e * B * w + b * w, w) for e in range(E)]
        if K:
            acc.append(Acesso(num_bonus.id, Modo.LER, b, 1))
        acc += [Acesso(novo[n].id, Modo.GRAVAR, b, 1) for n in ('seq_lens', 'logical_positions', 'token_to_req',
                                                              'slot_mapping', 'compressed_slot_mapping')]
        acc += [Acesso(novo['positions'].id, Modo.GRAVAR, e * B + b, 1) for e in range(E)]
        c.tarefa(nome('metadados.req%d' % b), Opcode.COPIAR, requisicao=b, quantidade=1, acessos=tuple(acc),
                 parametros={'M': B, 'K': K, 'PARTES': E, 'TAMANHO': cols, 'PAGINA': QSA['PAGINA'],
                             'COMPRESSAO': QSA['RATIO'], 'CORPO': CORPO_QSA_DRAFT_METADADOS})
    return dict(novo, block_tables=tabela)


def qkv_colunas_por_tarefa(m, arquitetura=None):
    """DEF-MOE (gfx950): colunas por tarefa da qkv_proj. No grid 512 as 832 tiles de 16 colunas por bloco de linhas
    ocupavam duas ondas (B2: 2 nós da qkv no CP, +0,5 ms); em M>=2 (árvore CADEIA, cadeia única K2560 numa wave) a
    tarefa leva duas tiles, uma por wave (qsa_projecao_corpo, tiles=2): 416 tarefas, cada tile com a mesma cadeia K da
    tarefa de 16 colunas (bits iguais). M1 (LSU4 Tensile) e o gfx942 seguem com 16. Em M>8 (B4) a qkv já sai do CP
    com 16 colunas e a de 32 só desloca a espera para a atenção (t4c0 -0,15 ms com 16): só M2..M8."""
    from runtime.alvo_gpu import resolver_alvo
    return 32 if 2 <= m <= 8 and resolver_alvo(arquitetura).gfx == 'gfx950' else 16


def _proj(c, nome, x, w, y, *, m, n, k, apos=(), colunas=None, largura=16):
    """Tiles da projeção QSA (qkv, indexer, o_proj) por bloco de 16 linhas.

    @param apos: tarefas que a tile j espera além dos dados (PROF-GEMM qkv_apos_indexer: a tile j depende de apos[j%len])
    @param colunas: colunas iniciais das tiles (None = todas)
    @param largura: colunas por tarefa (16; 32 só na qkv gfx950, qkv_colunas_por_tarefa)
    @return: None
    @throws ValueError: largura fora do contrato
    @llmdoc PORTE-395: no alvo com recorte (gfx1151), sem `colunas`, as N colunas saem em ondas x grid_programa faixas
        (runtime/recorte_grid.py, classe qsa_proj) por bloco de linhas; nos CDNA, as tiles de antes.
    """
    from grafo.descritores import Acesso, Modo, Opcode
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte
    if largura not in (16, 32) or (largura == 32 and (colunas is not None or n != 13312 or m < 2)):
        raise ValueError('Projeção QSA: 32 colunas por tarefa só na qkv M>=2 com todas as colunas')
    rc = recorte_do_alvo() if colunas is None else None
    faixas = (faixas_recorte(n, grid_do_recorte(), **rc['qsa_proj']) if rc is not None else
              [(col, largura) for col in (range(0, n, largura) if colunas is None else colunas)])
    j = 0
    for bm in range((m + 15) // 16):
        rows = range(bm * 16, min(m, bm * 16 + 16))
        for col, largura in faixas:
            acc = (Acesso(x.id, Modo.LER, 0, m * k), Acesso(w.id, Modo.LER, 0, n * k)) + tuple(
                Acesso(y.id, Modo.GRAVAR, r * n + col, largura) for r in rows)
            c.tarefa('%s.tile.%d.%d' % (nome, bm, col // 16), Opcode.GEMM, cabeca=bm, inicio=col, quantidade=largura,
                     acessos=acc, parametros={'M': m, 'N': n, 'K': k, 'CORPO': CORPO_QSA_PROJECAO_BF16},
                     dependencias=(apos[j % len(apos)],) if apos else ())
            j += 1


def emitir_camada_qsa(c, prefixo, mixed, saida, p, ctl, *, draft=False):
    """Emite uma camada QSA de decode no construtor do caller; devolve ids/buffers.

    @param c: construtor do grafo
    @param prefixo: alias da camada
    @param mixed: x do bloco BF16 [M][2560]
    @param saida: saída do bloco [M][2560] (BF16 no U4; F32 na forma W8A16 do gfx1151)
    @param p: plano (plano_qsa_u4 ou plano_qsa_w8a16_395)
    @param ctl: controles do modelo (controles_qsa)
    @param draft: atenção do draft (U4)
    @return: dict com ids e buffers da camada
    @throws ValueError: fronteira fora do contrato do plano
    @llmdoc PORTE-395: o plano W8A16 (forma FORMA_QSA_W8A16_395) vai para _emitir_camada_qsa_w8a16_395 (§9.qsahc,
        CORPO 37); os demais planos seguem o U4 de antes, sem mudança.
    """
    if p.get('forma') == FORMA_QSA_W8A16_395:
        return _emitir_camada_qsa_w8a16_395(c, prefixo, mixed, saida, p, ctl)
    from grafo.descritores import Acesso, Modo, Opcode
    A = Acesso
    B, T, M, W, G = p['B'], p['T'], p['M'], p['largura'], p['grupos']
    P, cols = p['paginas'], p['colunas']
    if (mixed.forma != (M, 2560) or saida.forma != (M, 2560) or mixed.dtype != 'bf16' or saida.dtype != 'bf16'
            or saida.categoria in ('peso', 'entrada')):
        raise ValueError('Fronteira QSA U4 exige mixed/saída M x 2560 BF16')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    npd = p['norma_peso']
    w_qkv = b('qkv_proj.weight', (13312, 2560), 'bf16', 'peso')
    w_idx = b('indexer.index_qk_proj.weight', (640, 2560), 'bf16', 'peso')
    w_o = b('o_proj.weight', (2560, 6144), 'bf16', 'peso')
    w_qn, w_kn = b('q_norm.weight', (256,), npd, 'peso'), b('k_norm.weight', (256,), npd, 'peso')
    w_iqn = b('indexer.q_layernorm.weight', (128,), 'bf16', 'peso')
    w_ikn = b('indexer.k_layernorm.weight', (128,), 'bf16', 'peso')
    tab = p['rope_tabela']
    cos, sin = b('rotary_emb.cos_cache', (p['rope_posicoes'], 32), tab, 'peso'), b('rotary_emb.sin_cache', (p['rope_posicoes'], 32), tab, 'peso')
    icos = b('indexer.rotary_emb.cos_cache', (p['rope_posicoes'], 32), tab, 'peso')
    isin = b('indexer.rotary_emb.sin_cache', (p['rope_posicoes'], 32), tab, 'peso')
    k_cache, v_cache = b('k_cache', (P, 16, 2, 256), 'bf16', 'estado'), b('v_cache', (P, 16, 2, 256), 'bf16', 'estado')
    raw = b('raw_key_cache', (P, 16, 1, 128), 'bf16', 'estado')
    comp = b('compressed_key_cache', (P, 4, 1, 128), 'bf16', 'estado')
    qkv, idx = b('qkv', (M, 13312), 'bf16'), b('index_qk', (M, 640), 'bf16')
    qn, kn = b('qk_norm.q', (M, 24, 256), 'bf16'), b('qk_norm.k', (M, 2, 256), 'bf16')
    qr, kr = b('rope.q', (M, 24, 256), 'bf16'), b('rope.k', (M, 2, 256), 'bf16')
    iqn, iqr = b('indexer.q_norm', (M, 4, 128), 'bf16'), b('indexer.q_rope', (M, 4, 128), 'bf16')
    pooled, first = b('indexer.pooled', (M, 1, 128), 'bf16'), b('indexer.primeiras_posicoes', (M, 3), 'i64')
    pkn, pkr = b('indexer.pooled_norm', (M, 1, 128), 'bf16'), b('indexer.pooled_rope', (M, 1, 128), 'bf16')
    scores, ids64 = b('seletor.scores', (M, G), 'f32'), b('seletor.ids_i64', (M, W), 'i64')
    ids = b('seletor.ids', (M, W), 'i32')
    attn, gated = b('atencao.saida', (M, 24, 256), 'bf16'), b('gate.saida', (M, 6144), 'bf16')
    st = {n: b('status.' + n, forma, 'i32') for n, forma in (
        ('dual_q', (M * 24,)), ('dual_k', (M * 2,)), ('rope_qk', (M,)), ('kv', (M,)), ('index_q_norma', (M * 4,)),
        ('index_q_rope', (M,)), ('raw', (M,)), ('pooling', (M,)), ('pooled_norma', (M,)), ('pooled_rope', (M,)),
        ('comprimido', (M,)), ('seletor', (M,)), ('atencao', (M,)), ('gate', (M,)))}
    pos = ctl['positions']
    eixo = 0 if p['posicoes_eixos'] == 1 else p['posicoes_passo']
    secoes = p['secoes'][0] | (p['secoes'][1] << 8) | (p['secoes'][2] << 16)
    rope_par = {'ROTARY': 64, 'CONTEXTO': p['rope_posicoes'], 'GRUPOS': secoes,
                'ENTRADA_ISOLADA': int(p['interleaved']), 'CORPO': CORPO_QSA_ROPE}
    corpo_idx = CORPO_QSA_NORMA_INDEXER if p['indexer_norma'] == 'op7' else CORPO_QSA_NORMA
    norma_par = {'EPS_BITS': EPS_BITS, 'GEMMA': 1}

    def pos_span(row):
        return A(pos.id, Modo.LER, row, 2 * eixo + 1 if eixo else 1)

    t0 = len(c.tarefas)
    if p.get('indexer_primeiro'):
        # P3-QSA: as 40*ceil(M/16) tarefas da projeção do indexer (caminho crítico: store.raw -> pooling -> score ->
        # seletor) entram na fila antes das 832*ceil(M/16) da qkv_proj (folga até a atenção); sem dependência entre
        # as duas (só leem mixed), mesma lista a menos da ordem.
        _proj(c, prefixo + '.indexer.index_qk_proj', mixed, w_idx, idx, m=M, n=640, k=2560)
    t_idx = tuple(range(t0, len(c.tarefas))) if p.get('qkv_apos_indexer') else ()

    def store_raw():
        return c.tarefa(prefixo + '.indexer.store.raw', Opcode.QSA_CACHE, quantidade=M,
                        acessos=(A(raw.id, Modo.LER_GRAVAR, 0, raw.elementos), A(ctl['slot_mapping'].id, Modo.LER, 0, M),
                                 A(st['raw'].id, Modo.GRAVAR, 0, M))
                        + tuple(A(idx.id, Modo.LER, row * 640 + 512, 128) for row in range(M)),
                        parametros={'M': M, 'PAGINA': 16, 'CORPO': CORPO_QSA_CACHE_INDICE})
    if p.get('qkv_apos_raw'):
        # P5-ESPERA-POOLING: store.raw antes da qkv_proj; as tiles da qkv dependem dele (só ordem).
        t_idx = (store_raw().id,)
    gate_tardio = bool(p.get('qkv_gate_apos_pooling'))
    unico = bool(p.get('pooling_unico'))
    if unico and (not p.get('fusoes') or p.get('qkv_apos_raw') or gate_tardio or p['indexer_norma'] != 'op7'):
        raise ValueError('pooling_unico exige fusoes e norma op7, sem qkv_apos_raw/qkv_gate_apos_pooling')
    _proj(c, prefixo + '.qkv_proj', mixed, w_qkv, qkv, m=M, n=13312, k=2560, apos=t_idx,
          colunas=range(QKV_Q, 13312, 16) if gate_tardio else None,
          largura=16 if gate_tardio else qkv_colunas_por_tarefa(M))
    fus = bool(p.get('fusoes'))
    rope_sem_corpo = {k: v for k, v in rope_par.items() if k != 'CORPO'}
    if p['indexer_norma'] != 'op7' and fus:
        raise ValueError('Fusões QSA (R82) exigem a norma do indexer op7')
    for row in range(M if fus else 0):
        # R82 (CORPO 36): norma op2 da cabeça -> RoPE da cabeça (24 Q e depois 2 K, como o RoPE da linha); a cabeça 0
        # publica o status RoPE da linha. Mesmos buffers/status intermediários (qk_norm) publicados.
        for hh in range(26):
            q = hh < 24
            h = hh if q else hh - 24
            base, w, out, s_, heads, rout = (QKV_Q, w_qn, qn, st['dual_q'], 24, qr) if q else \
                (QKV_K, w_kn, kn, st['dual_k'], 2, kr)
            acc = (A(qkv.id, Modo.LER, row * 13312 + base + h * 256, 256), A(w.id, Modo.LER, 0, 256),
                   A(out.id, Modo.GRAVAR, (row * heads + h) * 256, 256), A(s_.id, Modo.GRAVAR, row * heads + h, 1),
                   A(cos.id, Modo.LER, 0, cos.elementos), A(sin.id, Modo.LER, 0, sin.elementos), pos_span(row),
                   A(rout.id, Modo.GRAVAR, (row * heads + h) * 256, 256))
            if not hh:
                acc += (A(st['rope_qk'].id, Modo.GRAVAR, row, 1),)
            c.tarefa('%s.qk_norm_rope.%s.r%d.h%d' % (prefixo, 'q' if q else 'k', row, h), Opcode.NORMA,
                     requisicao=row // T, cabeca=hh, inicio=row, quantidade=256, acessos=acc,
                     parametros=dict(norma_par, **rope_sem_corpo, DIM=256, HEADS_Q=24, HEADS_KV=2, TAMANHO=eixo, K=2,
                                     CORPO=CORPO_QSA_NORMA_ROPE))
    for row in range(0 if fus else M):
        for h, (base, w, out, s, heads) in enumerate([(QKV_Q, w_qn, qn, st['dual_q'], 24)] * 24 + [(QKV_K, w_kn, kn, st['dual_k'], 2)] * 2):
            hh = h if h < 24 else h - 24
            c.tarefa('%s.qk_norm.%s.r%d.h%d' % (prefixo, 'q' if h < 24 else 'k', row, hh), Opcode.NORMA,
                     requisicao=row // T, cabeca=hh, inicio=row, quantidade=256,
                     acessos=(A(qkv.id, Modo.LER, row * 13312 + base + hh * 256, 256), A(w.id, Modo.LER, 0, 256),
                              A(out.id, Modo.GRAVAR, (row * heads + hh) * 256, 256),
                              A(s.id, Modo.GRAVAR, row * heads + hh, 1)),
                     parametros=dict(norma_par, CORPO=CORPO_QSA_NORMA))
    for row in range(0 if fus else M):
        c.tarefa('%s.rope.qk.r%d' % (prefixo, row), Opcode.QSA_PREPARAR, requisicao=row // T, inicio=row,
                 acessos=(A(qn.id, Modo.LER, row * 6144, 6144), A(qr.id, Modo.GRAVAR, row * 6144, 6144),
                          A(cos.id, Modo.LER, 0, cos.elementos), A(sin.id, Modo.LER, 0, sin.elementos), pos_span(row),
                          A(st['rope_qk'].id, Modo.GRAVAR, row, 1), A(kn.id, Modo.LER, row * 512, 512),
                          A(kr.id, Modo.GRAVAR, row * 512, 512)),
                 parametros=dict(rope_par, DIM=256, HEADS_Q=24, HEADS_KV=2, TAMANHO=eixo))
    c.tarefa(prefixo + '.store.kv', Opcode.QSA_CACHE, quantidade=M,
             acessos=(A(kr.id, Modo.LER, 0, M * 512), A(k_cache.id, Modo.LER_GRAVAR, 0, k_cache.elementos),
                      A(v_cache.id, Modo.LER_GRAVAR, 0, v_cache.elementos),
                      A(ctl['slot_mapping'].id, Modo.LER, 0, M), A(st['kv'].id, Modo.GRAVAR, 0, M))
             + tuple(A(qkv.id, Modo.LER, row * 13312 + QKV_V, 512) for row in range(M)),
             parametros={'M': M, 'PAGINA': 16, 'HEADS_KV': 2, 'DIM': 256, 'CORPO': CORPO_QSA_KV})
    # _select_tokens: indexer
    if not p.get('indexer_primeiro'):
        _proj(c, prefixo + '.indexer.index_qk_proj', mixed, w_idx, idx, m=M, n=640, k=2560)
    for row in range(M if fus else 0):
        # R82 (CORPO 36): norma op7 da cabeça do indexer -> RoPE da cabeça (a cabeça 0 publica o status da linha).
        for h in range(4):
            acc = (A(idx.id, Modo.LER, row * 640 + h * 128, 128), A(w_iqn.id, Modo.LER, 0, 128),
                   A(iqn.id, Modo.GRAVAR, (row * 4 + h) * 128, 128), A(st['index_q_norma'].id, Modo.GRAVAR, row * 4 + h, 1),
                   A(icos.id, Modo.LER, 0, icos.elementos), A(isin.id, Modo.LER, 0, isin.elementos), pos_span(row),
                   A(iqr.id, Modo.GRAVAR, (row * 4 + h) * 128, 128))
            if not h:
                acc += (A(st['index_q_rope'].id, Modo.GRAVAR, row, 1),)
            c.tarefa('%s.indexer.q_norm_rope.r%d.h%d' % (prefixo, row, h), Opcode.NORMA, requisicao=row // T,
                     cabeca=h, inicio=row, quantidade=128, acessos=acc,
                     parametros=dict(norma_par, **rope_sem_corpo, DIM=128, HEADS_Q=4, HEADS_KV=0, TAMANHO=eixo, K=7,
                                     CORPO=CORPO_QSA_NORMA_ROPE))
    for row in range(0 if fus else M):
        for h in range(4):
            c.tarefa('%s.indexer.q_layernorm.r%d.h%d' % (prefixo, row, h), Opcode.NORMA, requisicao=row // T,
                     cabeca=h, inicio=row, quantidade=128,
                     acessos=(A(idx.id, Modo.LER, row * 640 + h * 128, 128), A(w_iqn.id, Modo.LER, 0, 128),
                              A(iqn.id, Modo.GRAVAR, (row * 4 + h) * 128, 128),
                              A(st['index_q_norma'].id, Modo.GRAVAR, row * 4 + h, 1)),
                     parametros=dict(norma_par, CORPO=corpo_idx))
    for row in range(0 if fus else M):
        c.tarefa('%s.indexer.rope.q.r%d' % (prefixo, row), Opcode.QSA_PREPARAR, requisicao=row // T, inicio=row,
                 acessos=(A(iqn.id, Modo.LER, row * 512, 512), A(iqr.id, Modo.GRAVAR, row * 512, 512),
                          A(icos.id, Modo.LER, 0, icos.elementos), A(isin.id, Modo.LER, 0, isin.elementos),
                          pos_span(row), A(st['index_q_rope'].id, Modo.GRAVAR, row, 1)),
                 parametros=dict(rope_par, DIM=128, HEADS_Q=4, HEADS_KV=0, TAMANHO=eixo))
    tabela = {'PARTES': B, 'TAMANHO': cols}
    eixo_pooled = 1 if p['mrope'] else 0
    if unico:
        # ALARGA-POOL (CORPO 35 com 19+M acessos): store.raw -> pooling/norma K/RoPE das M linhas -> store.comprimido numa
        # tarefa, no
        # lugar do store.raw. Mesmos buffers e status publicados; os dois pools continuam estados com um writer só.
        c.tarefa(prefixo + '.indexer.pooling_unico', Opcode.QSA_COMPRIMIR, quantidade=M,
                 acessos=(A(raw.id, Modo.LER_GRAVAR, 0, raw.elementos), A(ctl['slot_mapping'].id, Modo.LER, 0, M),
                          A(st['raw'].id, Modo.GRAVAR, 0, M), A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                          A(ctl['token_to_req'].id, Modo.LER, 0, M), A(ctl['logical_positions'].id, Modo.LER, 0, M),
                          A(ctl['compressed_slot_mapping'].id, Modo.LER, 0, M),
                          A(pooled.id, Modo.GRAVAR, 0, M * 128), A(first.id, Modo.GRAVAR, 0, M * 3),
                          A(st['pooling'].id, Modo.GRAVAR, 0, M), A(w_ikn.id, Modo.LER, 0, 128),
                          A(pkn.id, Modo.GRAVAR, 0, M * 128), A(st['pooled_norma'].id, Modo.GRAVAR, 0, M),
                          A(icos.id, Modo.LER, 0, icos.elementos), A(isin.id, Modo.LER, 0, isin.elementos),
                          A(pkr.id, Modo.GRAVAR, 0, M * 128), A(st['pooled_rope'].id, Modo.GRAVAR, 0, M),
                          A(comp.id, Modo.LER_GRAVAR, 0, comp.elementos), A(st['comprimido'].id, Modo.GRAVAR, 0, M))
                 + tuple(A(idx.id, Modo.LER, row * 640 + 512, 128) for row in range(M)),
                 parametros=dict(tabela, M=M, PAGINA=16, ROPE_DESLOCAMENTO=int(draft), **norma_par,
                                 **rope_sem_corpo, DIM=128, HEADS_Q=1, HEADS_KV=0,
                                 K_QUANTIDADE=eixo_pooled, CORPO=CORPO_QSA_POOLING_PREPARADO))
    elif not p.get('qkv_apos_raw'):
        store_raw()
    for row in range(M if fus and not unico else 0):
        # R82 (CORPO 35): pooling -> norma K op7 -> RoPE pooled da linha numa tarefa; pooled/primeiras posições/
        # pooled_norm continuam publicados (gravados aqui; relidos pela própria tarefa, sem RAW externo).
        c.tarefa('%s.indexer.pooling_preparado.r%d' % (prefixo, row), Opcode.QSA_COMPRIMIR, requisicao=row // T,
                 inicio=row,
                 acessos=(A(raw.id, Modo.LER, 0, raw.elementos), A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                          A(ctl['token_to_req'].id, Modo.LER, 0, M), A(ctl['logical_positions'].id, Modo.LER, 0, M),
                          A(ctl['compressed_slot_mapping'].id, Modo.LER, 0, M),
                          A(pooled.id, Modo.GRAVAR, row * 128, 128), A(first.id, Modo.GRAVAR, row * 3, 3),
                          A(st['pooling'].id, Modo.GRAVAR, row, 1),
                          A(w_ikn.id, Modo.LER, 0, 128), A(pkn.id, Modo.GRAVAR, row * 128, 128),
                          A(st['pooled_norma'].id, Modo.GRAVAR, row, 1),
                          A(icos.id, Modo.LER, 0, icos.elementos), A(isin.id, Modo.LER, 0, isin.elementos),
                          A(pkr.id, Modo.GRAVAR, row * 128, 128), A(st['pooled_rope'].id, Modo.GRAVAR, row, 1)),
                 parametros=dict(tabela, M=M, PAGINA=16, ROPE_DESLOCAMENTO=int(draft), **norma_par,
                                 **rope_sem_corpo, DIM=128, HEADS_Q=1, HEADS_KV=0,
                                 K_QUANTIDADE=eixo_pooled, CORPO=CORPO_QSA_POOLING_PREPARADO))
    if gate_tardio:
        # P5-ESPERA-POOLING 2: tiles do gate da qkv_proj depois do pooling (tile j -> pooling da linha j%M).
        t_pool = tuple(t.id for t in c.tarefas[-M:])
        if [c.tarefas[i].nome for i in t_pool] != ['%s.indexer.pooling_preparado.r%d' % (prefixo, r) for r in range(M)]:
            raise ValueError('qkv_gate_apos_pooling: pooling preparado fora de ordem')
        _proj(c, prefixo + '.qkv_proj', mixed, w_qkv, qkv, m=M, n=13312, k=2560, apos=t_pool,
              colunas=range(QKV_GATE, QKV_Q, 16))
    for row in range(0 if fus else M):
        c.tarefa('%s.indexer.pooling.r%d' % (prefixo, row), Opcode.QSA_COMPRIMIR, requisicao=row // T, inicio=row,
                 acessos=(A(raw.id, Modo.LER, 0, raw.elementos), A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                          A(ctl['token_to_req'].id, Modo.LER, 0, M), A(ctl['logical_positions'].id, Modo.LER, 0, M),
                          A(ctl['compressed_slot_mapping'].id, Modo.LER, 0, M),
                          A(pooled.id, Modo.GRAVAR, row * 128, 128), A(first.id, Modo.GRAVAR, row * 3, 3),
                          A(st['pooling'].id, Modo.GRAVAR, row, 1)),
                 parametros=dict(tabela, M=M, PAGINA=16, ROPE_DESLOCAMENTO=int(draft), CORPO=CORPO_QSA_POOLING))
    for row in range(0 if fus else M):
        c.tarefa('%s.indexer.k_layernorm.r%d' % (prefixo, row), Opcode.NORMA, requisicao=row // T, inicio=row,
                 quantidade=128,
                 acessos=(A(pooled.id, Modo.LER, row * 128, 128), A(w_ikn.id, Modo.LER, 0, 128),
                          A(pkn.id, Modo.GRAVAR, row * 128, 128), A(st['pooled_norma'].id, Modo.GRAVAR, row, 1)),
                 parametros=dict(norma_par, CORPO=corpo_idx))
    for row in range(0 if fus else M):
        c.tarefa('%s.indexer.rope.pooled.r%d' % (prefixo, row), Opcode.QSA_PREPARAR, requisicao=row // T, inicio=row,
                 acessos=(A(pkn.id, Modo.LER, row * 128, 128), A(pkr.id, Modo.GRAVAR, row * 128, 128),
                          A(icos.id, Modo.LER, 0, icos.elementos), A(isin.id, Modo.LER, 0, isin.elementos),
                          A(first.id, Modo.LER, row * 3, 3 if eixo_pooled else 1),
                          A(st['pooled_rope'].id, Modo.GRAVAR, row, 1)),
                 parametros=dict(rope_par, DIM=128, HEADS_Q=1, HEADS_KV=0, TAMANHO=eixo_pooled))
    if not unico:
        c.tarefa(prefixo + '.indexer.store.comprimido', Opcode.QSA_CACHE, quantidade=M,
                 acessos=(A(comp.id, Modo.LER_GRAVAR, 0, comp.elementos),
                          A(ctl['compressed_slot_mapping'].id, Modo.LER, 0, M), A(st['comprimido'].id, Modo.GRAVAR, 0, M))
                 + tuple(A(pkr.id, Modo.LER, row * 128, 128) for row in range(M)),
                 parametros={'M': M, 'PAGINA': 4, 'CORPO': CORPO_QSA_CACHE_INDICE})
    seletor_par = dict(tabela, M=M, PAGINA=4, SELECIONADOS=W, GRUPOS=G, BUDGET=2048, COMPRESSAO=4,
                       CORPO=CORPO_QSA_SELETOR)
    if p.get('score_intercalado'):
        for row in range(M):
            for j in range(-(-G // SCORE_FAIXA)):
                faixas = faixas_score_intercalado(G, j)
                if not faixas or len(faixas) > 8:
                    raise ValueError('Score QSA intercalado: tarefa %d com %d faixas (1..8)' % (j, len(faixas)))
                c.tarefa('%s.seletor.r%d.score%d' % (prefixo, row, j), Opcode.QSA_SELECIONAR,
                         requisicao=row // T, inicio=row,
                         acessos=(A(iqr.id, Modo.LER, row * 512, 512), A(comp.id, Modo.LER, 0, comp.elementos),
                                  A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                                  A(ctl['token_to_req'].id, Modo.LER, 0, M),
                                  A(ctl['logical_positions'].id, Modo.LER, 0, M), A(ctl['seq_lens'].id, Modo.LER, 0, B))
                         + tuple(A(scores.id, Modo.GRAVAR, row * G + k, n) for k, n in faixas),
                         parametros=dict(seletor_par, CORPO=CORPO_QSA_SELETOR_SCORE, K_INICIO=faixas[0][0],
                                         K_QUANTIDADE=SCORE_INTERCALADO_BLOCO))
    elif p.get('seletor_score_tarefas'):
        for row in range(M):
            for k0 in range(0, G, SCORE_FAIXA):
                n = min(SCORE_FAIXA, G - k0)
                c.tarefa('%s.seletor.r%d.score%d' % (prefixo, row, k0 // SCORE_FAIXA), Opcode.QSA_SELECIONAR,
                         requisicao=row // T, inicio=row,
                         acessos=(A(iqr.id, Modo.LER, row * 512, 512), A(comp.id, Modo.LER, 0, comp.elementos),
                                  A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                                  A(ctl['token_to_req'].id, Modo.LER, 0, M),
                                  A(ctl['logical_positions'].id, Modo.LER, 0, M), A(ctl['seq_lens'].id, Modo.LER, 0, B),
                                  A(scores.id, Modo.GRAVAR, row * G + k0, n)),
                         parametros=dict(seletor_par, CORPO=CORPO_QSA_SELETOR_SCORE, K_INICIO=k0,
                                         K_QUANTIDADE=SCORE_FAIXA))
    if p.get('seletor_score_tarefas'):
        seletor_par['ENTRADA_ISOLADA'] = 1
    modo_scores = Modo.LER if p.get('seletor_score_tarefas') else Modo.GRAVAR
    partes = p.get('seletor_partes', 0)
    for row in range(M):
        if partes:  # ALARGA-SEL: P partes por linha; só a parte 0 grava o erro da linha
            for j, (f0, fq) in enumerate(faixas_seletor(W, 4, partes)):
                c.tarefa('%s.seletor.r%d.p%d' % (prefixo, row, j), Opcode.QSA_SELECIONAR, requisicao=row // T,
                         inicio=row,
                         acessos=(A(iqr.id, Modo.LER, row * 512, 512), A(comp.id, Modo.LER, 0, comp.elementos),
                                  A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                                  A(ctl['token_to_req'].id, Modo.LER, 0, M),
                                  A(ctl['logical_positions'].id, Modo.LER, 0, M), A(ctl['seq_lens'].id, Modo.LER, 0, B),
                                  A(scores.id, modo_scores, row * G, G), A(ids64.id, Modo.GRAVAR, row * W + f0, fq),
                                  A(ids.id, Modo.GRAVAR, row * W + f0, fq))
                         + ((A(st['seletor'].id, Modo.GRAVAR, row, 1),) if not f0 else ()),
                         parametros=dict(seletor_par, K_INICIO=f0, K_QUANTIDADE=fq))
            continue
        c.tarefa('%s.seletor.r%d' % (prefixo, row), Opcode.QSA_SELECIONAR, requisicao=row // T, inicio=row,
                 acessos=(A(iqr.id, Modo.LER, row * 512, 512), A(comp.id, Modo.LER, 0, comp.elementos),
                          A(ctl['block_tables'].id, Modo.LER, 0, B * cols), A(ctl['token_to_req'].id, Modo.LER, 0, M),
                          A(ctl['logical_positions'].id, Modo.LER, 0, M), A(ctl['seq_lens'].id, Modo.LER, 0, B),
                          A(scores.id, modo_scores, row * G, G), A(ids64.id, Modo.GRAVAR, row * W, W),
                          A(ids.id, Modo.GRAVAR, row * W, W), A(st['seletor'].id, Modo.GRAVAR, row, 1)),
                 parametros=seletor_par)
    att_par = dict(tabela, M=M, HEADS_Q=24, HEADS_KV=2, DIM=256, SELECIONADOS=W, PAGINA=16, EPS_BITS=ESCALA_BITS,
                   CORPO=CORPO_QSA_ATENCAO)
    if W == 2051:
        att_par.update(QSA_KV_SPLITS=p['kv_splits'], QSA_BLOCK_N=p['block_n'])
    if p.get('atencao_split'):
        gate_fundido = (qkv, gated, st['gate']) if p.get('gate_fundido') else None
        _emitir_atencao_split(c, prefixo, p, ctl, qr, k_cache, v_cache, ids, attn, st['atencao'], att_par,
                              gate_fundido=gate_fundido)
    for row in range(M if not p.get('atencao_split') else 0):
        for h in range(24):
            off = (row * 24 + h) * 256
            acc = (A(qr.id, Modo.LER, off, 256), A(k_cache.id, Modo.LER, 0, k_cache.elementos),
                   A(v_cache.id, Modo.LER, 0, v_cache.elementos), A(ids.id, Modo.LER, row * W, W),
                   A(ctl['block_tables'].id, Modo.LER, 0, B * cols), A(ctl['token_to_req'].id, Modo.LER, 0, M),
                   A(attn.id, Modo.GRAVAR, off, 256))
            if not h:
                acc += (A(st['atencao'].id, Modo.GRAVAR, row, 1),)
            c.tarefa('%s.atencao.r%d.h%d' % (prefixo, row, h), Opcode.QSA_ATENDER, requisicao=row // T, cabeca=h,
                     inicio=row, acessos=acc, parametros=att_par)
    for row in range(0 if p.get('gate_fundido') and p.get('atencao_split') else M):  # P3-QSA: gate no redutor
        c.tarefa('%s.gate.r%d' % (prefixo, row), Opcode.QSA_ATENDER, requisicao=row // T, inicio=row, quantidade=6144,
                 acessos=(A(attn.id, Modo.LER, row * 6144, 6144), A(qkv.id, Modo.LER, row * 13312 + QKV_GATE, 6144),
                          A(gated.id, Modo.GRAVAR, row * 6144, 6144), A(st['gate'].id, Modo.GRAVAR, row, 1)),
                 parametros={'CORPO': CORPO_QSA_GATE})
    _proj(c, prefixo + '.o_proj', gated, w_o, saida, m=M, n=2560, k=6144)
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id, 'draft': draft,
            'estados': [k_cache.id, v_cache.id, raw.id, comp.id]}


def _emitir_atencao_split(c, prefixo, p, ctl, qr, k_cache, v_cache, ids, attn, status, att_par, gate_fundido=None):
    """R69b: CORPO 32 por (linha, cabeça KV, partição) e CORPO 33 por (linha, cabeça Q)."""
    from grafo.descritores import Acesso as A, Modo, Opcode
    B, T, M, W, cols = p['B'], p['T'], p['M'], p['largura'], p['colunas']
    S = particoes_split(p)
    b = lambda nome, forma: c.buffer(prefixo + '.' + nome, forma, 'f32', 'temporario')  # noqa: E731
    parciais, maximos, dens = b('atencao.parciais', (M, 2, S, 12, 256)), b('atencao.maximos', (M, 2, S, 12)), \
        b('atencao.denominadores', (M, 2, S, 12))
    par = dict(att_par, CORPO=CORPO_QSA_ATENCAO_SPLIT)
    for row in range(M):
        for kh in range(2):
            for q in range(S):
                g = (row * 2 + kh) * S + q
                c.tarefa('%s.atencao.r%d.kv%d.p%d' % (prefixo, row, kh, q), Opcode.QSA_ATENDER, requisicao=row // T,
                         cabeca=kh, inicio=row,
                         acessos=(A(qr.id, Modo.LER, (row * 24 + kh * 12) * 256, 12 * 256),
                                  A(k_cache.id, Modo.LER, 0, k_cache.elementos),
                                  A(v_cache.id, Modo.LER, 0, v_cache.elementos), A(ids.id, Modo.LER, row * W, W),
                                  A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                                  A(ctl['token_to_req'].id, Modo.LER, 0, M),
                                  A(parciais.id, Modo.GRAVAR, g * 12 * 256, 12 * 256),
                                  A(maximos.id, Modo.GRAVAR, g * 12, 12), A(dens.id, Modo.GRAVAR, g * 12, 12)),
                         parametros=dict(par, K_INICIO=q))
    par = dict(att_par, CORPO=CORPO_QSA_ATENCAO_REDUZIR)
    for row in range(M):
        for h in range(24):
            g0 = (row * 2 + h // 12) * S
            acc = (A(parciais.id, Modo.LER, g0 * 12 * 256, S * 12 * 256), A(maximos.id, Modo.LER, g0 * 12, S * 12),
                   A(dens.id, Modo.LER, g0 * 12, S * 12), A(ctl['block_tables'].id, Modo.LER, 0, B * cols),
                   A(ctl['token_to_req'].id, Modo.LER, 0, M), A(attn.id, Modo.GRAVAR, (row * 24 + h) * 256, 256))
            if not h:
                acc += (A(status.id, Modo.GRAVAR, row, 1),)
            if gate_fundido is not None:
                # P3-QSA: o redutor da cabeça h publica também gated[row, h*256:(h+1)*256] (a conta do CORPO 29) e,
                # na cabeça 0, o status do gate da linha.
                qkv, gated, st_gate = gate_fundido
                acc += (A(qkv.id, Modo.LER, row * 13312 + QKV_GATE + h * 256, 256),
                        A(gated.id, Modo.GRAVAR, (row * 24 + h) * 256, 256))
                if not h:
                    acc += (A(st_gate.id, Modo.GRAVAR, row, 1),)
            c.tarefa('%s.atencao.r%d.h%d' % (prefixo, row, h), Opcode.QSA_ATENDER, requisicao=row // T, cabeca=h,
                     inicio=row, acessos=acc, parametros=par)


# PORTE-395 §9.qsahc (PORTE-GFX1151-STUBS.md, porte395-integ a37b219b): camada QSA W8A16 da F3 no persistente do
# gfx1151, toda no CORPO 37 (qsahc_w8a16.h, QSAHC_CORPO_QSA). Constantes do "Contrato para F6": linhas da entrada
# fundida (q|gate, k, v, index_qk), TOKENS_MAX, cabeças, dimensões, página de 16 tokens, compressão 4 e itens do
# QSA_PREPARAR por linha (24 Q + 2 K + 2 V + 4 IQ + 1 raw/compressão). Contexto do frame de forma do gfx1151: o teto
# da etapa 2 da meta MK395 de 25/11/2026 (contexto de 262.144 tokens), G = ⌊contexto/4⌋ + 1 ≤ 65.536; acima de
# 12.288 grupos o persistente seleciona em janelas (executar_qsahc_selecionar_janelas).
FORMA_QSA_W8A16_395 = 'W8A16_395'
CORPO_QSA_W8A16_395 = 37
QSA395_ENTRADA, QSA395_TOKENS_MAX, QSA395_ATN, QSA395_H = (dimensao('ATENCAO_LINHAS_ENTRADA'), 2051,
                                                          dimensao('ATENCAO_DIM'), dimensao('OCULTO'))
QSA395_CQ, QSA395_CKV, QSA395_QKV, QSA395_D, QSA395_IDX, QSA395_DIDX = (
    dimensao('ATENCAO_CABECAS_Q'), dimensao('ATENCAO_CABECAS_KV'), dimensao('ATENCAO_Q_POR_KV'),
    dimensao('ATENCAO_DIM_CABECA'), dimensao('INDEXADOR_CABECAS'), dimensao('INDEXADOR_DIM_CABECA'))
QSA395_PAGINA, QSA395_COMPRESSAO = 16, 4
QSA395_ITENS = QSA395_CQ + 2 * QSA395_CKV + QSA395_IDX + 1
# Contexto padrão do frame de forma (teto da etapa 2). Os programas de produção de outro T por vaga (65536 na B41439CS)
# o trocam por configurar_contexto_qsa_395 antes de gerar, em vez de uma cópia do gerador por contexto.
CONTEXTO_QSA_395 = 262144


def configurar_contexto_qsa_395(contexto):
    """Troca o contexto padrão dos planos QSA W8A16 do gfx1151 (CONTEXTO_QSA_395) para os programas gerados depois.

    @param contexto: tokens da sequência no fim do passo (T por vaga dos programas de serve)
    @return: None
    @throws ValueError: contexto que não é inteiro positivo múltiplo da página (16)
    @llmdoc plano_qsa_w8a16_395 lê CONTEXTO_QSA_395 em cada chamada sem contexto explícito (alvo, verify, draft e
        draft-m1-sem-cabeca); o re-draft recebe o contexto por parâmetro. Equivale à cópia do gerador com só esta
        constante trocada (contexto-T-gerador-20261130/g<T>), que gerou os programas de 65536.
    """
    global CONTEXTO_QSA_395
    if type(contexto) is not int or contexto <= 0 or contexto % QSA395_PAGINA:
        raise ValueError('contexto QSA W8A16 %r: inteiro positivo múltiplo de %d' % (contexto, QSA395_PAGINA))
    CONTEXTO_QSA_395 = contexto


def _faixas_395(total, largura):
    """Faixas (início, quantidade) de `largura` cobrindo `total`, a última menor.

    @param total: elementos
    @param largura: elementos por faixa
    @return: list de (início, quantidade)
    """
    return [(i, min(largura, total - i)) for i in range(0, total, largura)]


def plano_qsa_w8a16_395(*, requests, tokens_request, contexto=None, rope_deslocamento=0):
    """Plano da camada QSA W8A16 do gfx1151 (§9.qsahc), com a partição medida na INTEG.

    @param requests: B
    @param tokens_request: T (M = B·T linhas, 1..64)
    @param contexto: tokens da sequência no fim do passo (teto do frame); o cache tem contexto − M antes do passo;
        None = CONTEXTO_QSA_395 lido na chamada (configurar_contexto_qsa_395)
    @param rope_deslocamento: 0 = alvo; 1 = QSA48 do draft do MTP (RoPE na posição comprimento + 1, STUBS §9.draft)
    @return: dict do plano com forma = FORMA_QSA_W8A16_395 (com 'rope_deslocamento' só quando 1)
    @throws ValueError: forma fora do contrato (M > 64, G > 65.536, P·tp·16 < 2051) ou deslocamento fora de 0/1
    @llmdoc tp (QSA_BLOCK_N) é o da primitiva para o M (2 até M 4, 4 até 16, 8 até 32, 16 acima) e P = ⌈⌈2051/16⌉/tp⌉.
        B = 1: as M linhas são tokens seguidos da mesma sequência (TAMANHO 0, uma tabela de páginas); B > 1: uma linha
        por requisição (TAMANHO = páginas por linha). Partição: entrada 176 linhas, o_proj 32, preparar 4 itens (M <= 4)
        ou 16, pontuar >= 128 grupos (~320 tarefas), atender 4 partes x 1 cabeça KV x bloco de até 4 linhas. O
        deslocamento do RoPE vai no QSA_PREPARAR (parâmetro ROPE_DESLOCAMENTO); o plano do alvo fica sem a chave.
    """
    if contexto is None:
        contexto = CONTEXTO_QSA_395
    if any(type(x) is not int for x in (requests, tokens_request, contexto, rope_deslocamento)):
        raise ValueError('QSA W8A16 exige inteiros')
    if rope_deslocamento not in (0, 1):
        raise ValueError('QSA W8A16: ROPE_DESLOCAMENTO 0 (alvo) ou 1 (draft do MTP)')
    M = requests * tokens_request
    if requests != 1 and tokens_request != 1:
        raise ValueError('QSA W8A16 (§9.qsahc): sequência (B = 1) ou M requisições de uma linha (T = 1)')
    antes = contexto - M if requests == 1 else contexto - 1
    G = antes // QSA395_COMPRESSAO + 1
    if requests == 1 and tokens_request in (16, 32, 64) and rope_deslocamento == 0:
        # @llmdoc Prefill gfx1151: a última linha já vê os grupos completos do contexto final.
        # O seletor aplica a máscara causal por comprimento; não truncar esses grupos pelo contexto antes do bloco.
        G = max(G, contexto // QSA395_COMPRESSAO)
    tp = 2 if M <= 4 else 4 if M <= 16 else 8 if M <= 32 else 16
    P = -(-(-(-QSA395_TOKENS_MAX // QSA395_PAGINA)) // tp)
    if not 1 <= M <= 64 or antes < 0 or G > 65536 or P > 256 or P * tp * 16 < QSA395_TOKENS_MAX:
        raise ValueError('QSA W8A16 (§9.qsahc) exige M 1..64, G <= 65536 e P <= 256')
    pag_linha = -(-contexto // QSA395_PAGINA)
    paginas = pag_linha if requests == 1 else pag_linha * M
    return dict(B=requests, T=tokens_request, M=M, forma=FORMA_QSA_W8A16_395, contexto=contexto, G=G, tp=tp, P=P,
                paginas=paginas, passo_tabela=0 if requests == 1 else pag_linha,
                largura_entrada=176, largura_o_proj=32, itens_preparar=4 if M <= 4 else 16,
                grupos_pontuar=max(128, (G * M // 320 + 127) // 128 * 128),
                **({'rope_deslocamento': 1} if rope_deslocamento else {}))


def tarefas_qsa_w8a16_395(p):
    """Contagem por etapa da camada QSA W8A16 (§9.qsahc).

    @param p: plano de plano_qsa_w8a16_395
    @return: dict etapa -> tarefas, com 'total'
    """
    M = p['M']
    r = {'ENTRADA': len(_faixas_395(QSA395_ENTRADA, p['largura_entrada'])),
         'PREPARAR': len(_faixas_395(M * QSA395_ITENS, p['itens_preparar'])),
         'PONTUAR': M * len(_faixas_395(p['G'], p['grupos_pontuar'])), 'SELECIONAR': M,
         'ATENDER': len(_faixas_395(p['P'], 4)) * QSA395_CKV * len(_faixas_395(M, min(M, 4))),
         'COMBINAR': M * QSA395_CQ, 'O_PROJ': len(_faixas_395(QSA395_H, p['largura_o_proj']))}
    r['total'] = sum(r.values())
    return r


def controles_qsa_w8a16_395(c, modelo, p):
    """Controles vivos da QSA W8A16 de um modelo (readonly, escritos pelo host antes do passo).

    @param c: construtor do grafo
    @param modelo: 'target' | 'draft'
    @param p: plano de plano_qsa_w8a16_395
    @return: dict com 'comprimentos' (I32 [M], posição do token novo) e 'tabela' (I32 de páginas)
    """
    b = lambda nome, forma: c.buffer('%s.qsa_w8a16.%s' % (modelo, nome), forma, 'i32', 'entrada')
    return {'comprimentos': b('comprimentos', (p['M'],)), 'tabela': b('tabela', (p['paginas'],))}


def gemv_w8a16_395(c, nome, x, peso, escala, saidas, *, m, n, k, corpo, faixas, extra=()):
    """Tarefas do GEMV W8A16 da F3 (§9.qsahc: entrada e o_proj CORPO 37; down+inject e up CORPO 2).

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param x: ativação BF16 [M][K] (a0, inteira)
    @param peso: peso INT8 [N][K] em binding FP8 de 1 B (a1, span da faixa)
    @param escala: escala F32 [N] (a2, span da faixa)
    @param saidas: função (início, quantidade) -> acessos de saída por linha (a[3+r], ou a3 + a[4+r] no up)
    @param m: M
    @param n: N
    @param k: K
    @param corpo: CORPO (37 ou 2)
    @param faixas: list de (início, quantidade) de linhas de peso, múltiplos de 4
    @param extra: acessos entre a2 e as saídas (o normado do up, a3)
    @return: list de ids
    @throws ValueError: faixa fora de múltiplos de 4
    @llmdoc Parâmetros M, N, K, CORPO, sem FP8. A saída não compartilha buffer com x, peso nem escala.
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    ids = []
    for c0, q in faixas:
        if c0 % 4 or q % 4 or c0 + q > n:
            raise ValueError('GEMV W8A16: faixa de linhas em múltiplos de 4 dentro de N')
        ids.append(c.tarefa('%s.%d' % (nome, c0), Opcode.GEMM, inicio=c0, quantidade=q,
                            acessos=(A(x.id, Modo.LER, 0, m * k), A(peso.id, Modo.LER, c0 * k, q * k),
                                     A(escala.id, Modo.LER, c0, q)) + tuple(extra) + tuple(saidas(c0, q)),
                            parametros={'M': m, 'N': n, 'K': k, 'CORPO': corpo}).id)
    return ids


def _emitir_camada_qsa_w8a16_395(c, prefixo, mixed, saida, p, ctl):
    """Camada QSA W8A16 do gfx1151: entrada -> preparar -> pontuar -> selecionar -> atender -> combinar -> o_proj.

    @param c: construtor do grafo
    @param prefixo: alias da camada (model.layers.N.self_attn)
    @param mixed: x do bloco BF16 [M][2560] (misturado do HC)
    @param saida: saída do o_proj F32 [M][2560] (lida pelo combine + norma HC W8A16)
    @param p: plano de plano_qsa_w8a16_395
    @param ctl: controles de controles_qsa_w8a16_395
    @return: dict com prefixo, faixa de tarefas, saída, estados e contagem por etapa
    @throws ValueError: plano ou fronteira fora do contrato
    @llmdoc Acessos na ordem e com os spans do "Contrato para F6" da §9.qsahc. Caches K/V/raw/comprimidas BF16
        paginados (estado da camada, modo 3 inteiros no preparar). Grupos cooperativos marcados no grafo e sem aresta
        interna (Construtor.marcar_grupo_cooperativo): preparar (caches, Q e IQ) e atender (parciais O e
        máximos/denominadores). Com `rope_deslocamento` no plano (QSA48 do draft do MTP, §9.draft) o preparar leva
        ROPE_DESLOCAMENTO 1; as outras etapas são as do alvo.
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    M, G, P, tp, NP = p['M'], p['G'], p['P'], p['tp'], p['paginas']
    if (p.get('forma') != FORMA_QSA_W8A16_395 or mixed.forma != (M, QSA395_H) or saida.forma != (M, QSA395_H)
            or mixed.dtype != 'bf16' or saida.dtype != 'f32' or saida.categoria in ('peso', 'entrada')):
        raise ValueError('QSA W8A16 (§9.qsahc) exige plano W8A16, x M x 2560 BF16 e saída M x 2560 F32')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    w_in = b('qkv_index_proj.weight', (QSA395_ENTRADA, QSA395_H), 'fp8', 'peso')
    s_in = b('qkv_index_proj.weight_scale', (QSA395_ENTRADA,), 'f32', 'peso')
    w_o = b('o_proj.weight', (QSA395_H, QSA395_ATN), 'fp8', 'peso')
    s_o = b('o_proj.weight_scale', (QSA395_H,), 'f32', 'peso')
    normas = [b(n, (d,), 'f32', 'peso') for n, d in (('q_norm.weight', QSA395_D), ('k_norm.weight', QSA395_D),
                                                     ('indexer.q_norm.weight', QSA395_DIDX),
                                                     ('indexer.k_norm.weight', QSA395_DIDX),
                                                     ('rotary_emb.frequencias', 32))]
    k_cache = b('w8a16.k_cache', (NP, QSA395_PAGINA, QSA395_CKV, QSA395_D), 'bf16', 'estado')
    v_cache = b('w8a16.v_cache', (NP, QSA395_PAGINA, QSA395_CKV, QSA395_D), 'bf16', 'estado')
    raw = b('w8a16.raw_key_cache', (NP, QSA395_PAGINA, QSA395_DIDX), 'bf16', 'estado')
    comp = b('w8a16.compressed_key_cache', (NP, QSA395_PAGINA // QSA395_COMPRESSAO, QSA395_DIDX), 'bf16', 'estado')
    entrada = b('w8a16.entrada', (M, QSA395_ENTRADA), 'f32')
    q = b('w8a16.q', (M, QSA395_ATN), 'bf16')
    iq = b('w8a16.iq', (M, QSA395_IDX * QSA395_DIDX), 'f32')
    escores = b('w8a16.escores', (M, G), 'f32')
    ids_sel = b('w8a16.ids', (M, QSA395_TOKENS_MAX), 'i32')
    contagem = b('w8a16.contagem', (M,), 'i32')
    po = M * QSA395_CKV * P * QSA395_QKV
    parc_o = b('w8a16.parciais_o', (po, QSA395_D), 'f32')
    parc_ml = b('w8a16.parciais_ml', (po, 2), 'f32')
    y = b('w8a16.y', (M, QSA395_ATN), 'bf16')
    comprimentos, tabela = ctl['comprimentos'], ctl['tabela']
    L, W, LW = Modo.LER, Modo.GRAVAR, Modo.LER_GRAVAR
    todo = lambda x, modo=L: A(x.id, modo, 0, x.elementos)
    t0 = len(c.tarefas)
    gemv_w8a16_395(c, prefixo + '.w8a16.entrada', mixed, w_in, s_in,
                   lambda c0, n: [A(entrada.id, W, r * QSA395_ENTRADA + c0, n) for r in range(M)],
                   m=M, n=QSA395_ENTRADA, k=QSA395_H, corpo=CORPO_QSA_W8A16_395,
                   faixas=_faixas_395(QSA395_ENTRADA, p['largura_entrada']))
    grupo = []
    for i0, n in _faixas_395(M * QSA395_ITENS, p['itens_preparar']):
        r0, r1 = i0 // QSA395_ITENS, (i0 + n - 1) // QSA395_ITENS
        grupo.append(c.tarefa(
            '%s.w8a16.preparar.%d' % (prefixo, i0), Opcode.QSA_PREPARAR, inicio=i0, quantidade=n,
            acessos=(todo(entrada),) + tuple(todo(x) for x in normas)
            + (todo(comprimentos), todo(tabela), todo(k_cache, LW), todo(v_cache, LW), todo(raw, LW),
               todo(comp, LW), A(q.id, W, r0 * QSA395_ATN, (r1 - r0 + 1) * QSA395_ATN),
               A(iq.id, W, r0 * QSA395_IDX * QSA395_DIDX, (r1 - r0 + 1) * QSA395_IDX * QSA395_DIDX)),
            parametros={'M': M, 'TAMANHO': p['passo_tabela'], 'CORPO': CORPO_QSA_W8A16_395,
                        **({'ROPE_DESLOCAMENTO': 1} if p.get('rope_deslocamento') else {})}).id)
    # Itens [inicio, inicio + quantidade) de M*ITENS, como qsa_preparar do host (caches, Q e IQ).
    c.marcar_grupo_cooperativo(grupo, [(c.tarefas[i].inicio, c.tarefas[i].inicio + c.tarefas[i].quantidade)
                                       for i in grupo], M * QSA395_ITENS)
    for r in range(M):
        for g0, n in _faixas_395(G, p['grupos_pontuar']):
            c.tarefa('%s.w8a16.pontuar.%d.%d' % (prefixo, r, g0), Opcode.QSA_PONTUAR, requisicao=r, inicio=g0,
                     quantidade=n, acessos=(todo(iq), todo(comp), todo(comprimentos), todo(tabela),
                                            A(escores.id, W, r * G + g0, n)),
                     parametros={'M': M, 'GRUPOS': G, 'TAMANHO': p['passo_tabela'], 'CORPO': CORPO_QSA_W8A16_395})
    for r in range(M):
        c.tarefa('%s.w8a16.selecionar.%d' % (prefixo, r), Opcode.QSA_SELECIONAR, inicio=r, quantidade=1,
                 acessos=(A(escores.id, L, r * G, G), todo(comprimentos),
                          A(ids_sel.id, W, r * QSA395_TOKENS_MAX, QSA395_TOKENS_MAX), A(contagem.id, W, r, 1)),
                 parametros={'M': M, 'GRUPOS': G, 'CORPO': CORPO_QSA_W8A16_395})
    grupo = []
    for p0, npart in _faixas_395(P, 4):
        for kv in range(QSA395_CKV):
            for m0, mq in _faixas_395(M, min(M, 4)):
                grupo.append(c.tarefa(
                    '%s.w8a16.atender.%d.%d.%d' % (prefixo, p0, kv, m0), Opcode.QSA_ATENDER, cabeca=kv, inicio=m0,
                    quantidade=mq, acessos=(todo(q), todo(k_cache), todo(v_cache), todo(tabela), todo(ids_sel),
                                            todo(contagem), todo(parc_o, W), todo(parc_ml, W)),
                    parametros={'M': M, 'PARTES': P, 'QSA_BLOCK_N': tp, 'TAMANHO': p['passo_tabela'],
                                'K_INICIO': p0, 'K_QUANTIDADE': npart, 'CORPO': CORPO_QSA_W8A16_395}).id)
    # Item = ordinal (bloco de P, cabeça KV, bloco de M) na ordem de emissão. O host (contratos_w8a16::qsa_atender)
    # marca o mesmo grupo com itens semânticos, uma faixa por parte em (cabeça·P + parte)·M + linha; a admissão
    # cruzada do porte395-serve (STUBS §12) confere que as duas marcações cobrem as mesmas tarefas.
    c.marcar_grupo_cooperativo(grupo, [(k, k + 1) for k in range(len(grupo))], len(grupo))
    for i in range(M * QSA395_CQ):
        c.tarefa('%s.w8a16.combinar.%d' % (prefixo, i), Opcode.SOMAR_PARCIAIS, inicio=i, quantidade=1,
                 acessos=(todo(parc_o), todo(parc_ml), todo(contagem), todo(entrada),
                          A(y.id, W, i * QSA395_D, QSA395_D)),
                 parametros={'M': M, 'PARTES': P, 'QSA_BLOCK_N': tp, 'CORPO': CORPO_QSA_W8A16_395})
    gemv_w8a16_395(c, prefixo + '.w8a16.o_proj', y, w_o, s_o,
                   lambda c0, n: [A(saida.id, W, r * QSA395_H + c0, n) for r in range(M)],
                   m=M, n=QSA395_H, k=QSA395_ATN, corpo=CORPO_QSA_W8A16_395,
                   faixas=_faixas_395(QSA395_H, p['largura_o_proj']))
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'estados': [k_cache.id, v_cache.id, raw.id, comp.id], 'por_etapa': tarefas_qsa_w8a16_395(p)}


SUFIXOS_ESTADO_QSA =('.k_cache', '.v_cache', '.raw_key_cache', '.compressed_key_cache')


def grafo_camada_48_u4(*, requests, tokens_request, plano_qsa, draft=True, draft_qsa=False, segmento=None,
                       camadas_gdn=None, camadas_qsa=CAMADAS_QSA, validar_estrutura=True, ple=True, **plano_gdn):
    """Lista U4: HC U2 + GDN U3 (+PLE U3b) + QSA U4 (12 camadas target e, opcional, a atenção do draft).

    plano_qsa: argumentos de plano_qsa_u4 sem requests/tokens_request. MoE (todas as camadas e o
    draft) continua `.bloco.saida` de entrada readonly (U5).
    R33: delega ao gerador único do passo (passo_composto_r33_mi300.grafo_passo_composto).
    """
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto
    if type(plano_qsa) is not dict or type(draft_qsa) is not bool or (draft_qsa and not draft):
        raise ValueError('Plano QSA U4 dict; draft_qsa exige draft=True')
    return grafo_passo_composto(requests=requests, tokens_request=tokens_request, draft=draft, segmento=segmento,
                                camadas_gdn=camadas_gdn, ple=ple, plano_qsa=plano_qsa, camadas_qsa=camadas_qsa,
                                draft_qsa=draft_qsa, validar_estrutura=validar_estrutura, prova='camada-48-u4-qsa',
                                limites=LIMITES_U4, **plano_gdn)


def planejar_vinculos_u4(graph):
    """(elementos, dtype, imutavel) por buffer; endereços vêm do caller."""
    codigo = {'f32': 1, 'bf16': 2, 'fp8': 3, 'i32': 4, 'i64': 5}
    return [(b.elementos, codigo[b.dtype], int(b.categoria in ('peso', 'entrada'))) for b in graph.buffers]


def conferir_lista_u4(graph):
    """Auditoria linear independente do Construtor/C++ (mesma regra U3, estados U3 + pools QSA).

    Ativações: writer único por faixa e RAW direto. Estados (categoria `estado` e estados de
    trabalho GDN): todo par sobreposto com escrita exige dependência direta do posterior ao anterior.
    """
    import bisect
    from grafo.descritores import Modo
    from runtime.gdn_composto_u3_mi300 import SUFIXOS_ESTADO, acessos_virtuais_cdna4
    # X15: somente os scratch conv/core da GDN FLA gfx950 têm escritores
    # versionados por request. Conferir corpo exato e RAW direto de TODOS os
    # escritores antes de classificá-los como estado transitório; nenhum outro
    # buffer/operador herda esta exceção ao writer único de ativações.
    virtuais = acessos_virtuais_cdna4(graph)
    estado = ({b.id for b in graph.buffers if b.categoria == 'estado' or b.nome.endswith(SUFIXOS_ESTADO)}
              | virtuais)
    deps = [set(t.dependencias) for t in graph.tarefas]
    # R42: categoria readonly por buffer e modos como int resolvidos uma vez (mesmas regras e mensagens).
    readonly = [b.categoria in ('peso', 'entrada') for b in graph.buffers]
    ler, gravar, ler_gravar = int(Modo.LER), int(Modo.GRAVAR), int(Modo.LER_GRAVAR)
    escritas, est = {}, {}
    for t in graph.tarefas:
        ds = t.dependencias
        if ds and max(ds) >= t.id:
            raise ValueError('Ids não topológicos: ' + t.nome)
        for a in t.acessos:
            modo = int(a.modo)
            if readonly[a.buffer]:
                if modo & gravar:
                    raise ValueError('Escrita em buffer readonly: ' + t.nome)
                continue
            if a.buffer in estado:
                est.setdefault(a.buffer, []).append((a.inicio, a.inicio + a.quantidade, t.id, modo))
            elif modo == ler_gravar:
                raise ValueError('Ativação U4 recusa leitura-escrita: ' + t.nome)
            elif modo & gravar:
                escritas.setdefault(a.buffer, []).append((a.inicio, a.inicio + a.quantidade, t.id))
    for fx in escritas.values():
        fx.sort()
        for (a0, a1, _), (b0, b1, _) in zip(fx, fx[1:]):
            if b0 < a1:
                raise ValueError('Writer duplo por faixa de ativação')
    starts = {b: [f[0] for f in fx] for b, fx in escritas.items()}
    raw = 0
    vazio = []
    bisect_right = bisect.bisect_right
    for t in graph.tarefas:
        for a in t.acessos:
            if not int(a.modo) & ler or a.buffer in estado or readonly[a.buffer]:
                continue
            fx = escritas.get(a.buffer, vazio)
            inicio = a.inicio
            fim = inicio + a.quantidade
            i = max(0, bisect_right(starts.get(a.buffer, vazio), inicio) - 1)
            cursor = inicio
            dt = deps[t.id]
            n = len(fx)
            while i < n and fx[i][0] < fim:
                s0, s1, w = fx[i]
                i += 1
                if s1 <= inicio:
                    continue
                if s0 > cursor or w not in dt:
                    raise ValueError('Leitura sem writer predecessor direto: ' + t.nome)
                if s1 > cursor:
                    cursor = s1
                raw += 1
            if cursor < fim:
                raise ValueError('Leitura sem produtor: ' + t.nome)
    versoes = 0
    for regs in est.values():
        regs.sort()
        ativos = []
        for r in regs:
            vivos = []
            for o in ativos:
                if o[1] <= r[0]:
                    continue
                vivos.append(o)
                if o[2] != r[2] and (o[3] | r[3]) & gravar:
                    depois, antes = max(o[2], r[2]), min(o[2], r[2])
                    if antes not in deps[depois]:
                        raise ValueError('Estado sem dependência direta entre versões: ' + graph.tarefas[depois].nome)
                    versoes += 1
            vivos.append(r)
            ativos = vivos
    return {'writers_ativacao': sum(len(f) for f in escritas.values()), 'leituras_raw': raw,
            'conflitos_estado_ordenados': versoes, 'buffers_estado': len(est)}


def caminho_critico(graph):
    """Maior cadeia de tarefas (ids topológicos): base para calibrar `limite_espera` (não é latência)."""
    prof = [0] * len(graph.tarefas)
    for t in graph.tarefas:
        prof[t.id] = 1 + max((prof[d] for d in t.dependencias), default=0)
    return max(prof, default=0)


def lancamentos_por_passo(*, draft_qsa=False):
    """Contagem estática de children persistentes por passo de decode (leitura dos owners, sem GPU).

    U3: fronteiras 12 QSA + 48 MoE no target (61 children) e QSA + MoE no draft (3).
    U4: as 12 fronteiras QSA target deixam de existir (48 MoE → 49 children); com draft_qsa
    a fronteira attn do draft também sai (draft: MoE → 2 children). PLE na camada 1 continua +1.
    """
    if type(draft_qsa) is not bool:
        raise ValueError('draft_qsa exige bool literal')
    target, draft = 48 + 1, 3 - int(draft_qsa)
    return {'U3_GDN': {'target': 61, 'draft': 3, 'total': 64},
            'U4_QSA': {'target': target, 'draft': draft, 'total': target + draft},
            'mais_PLE_camada1': 1,
            'removidos_por_camada_qsa': [
                'qsa_projecao_atom x3 (qkv, index_qk, o)', 'qsa_operacao_atom op2 x2 (DualRMS q/k) + op7 x2',
                'qsa_rope_atom x3', 'qsa_operacao_atom op5 (K/V)', 'qsa_cache_bf16_atom x2',
                'qsa_operacao_atom op1 (pooling)', 'qsa_score_select_atom', 'qsa_operacao_atom op3 (GQA)',
                'qsa_operacao_atom op4 (gate)', 'fronteira HC attn (1 child U2)'],
            'nota': 'contagem estática; latência/ocupação só por medição GPU'}
