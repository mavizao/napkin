"""U3-GDN: camada GDN de decode inteira na mesma lista persistente do bloco HC U2.

Gfx942 conserva a lista ReplaySSM (conv, reconstrução, update, publisher).
Gfx950 sem ReplaySSM usa conv L6, gates BF16/F32 e recorrência sequencial FLA
sobre VK F32 por token; não declara records/checkpoint/reconstrução.
Gfx1151 (PORTE-395) usa a recorrência integrada com estado ReplaySSM exato
(CONV-QK -> COLUNAS -> PORTA, PORTE-GFX1151-STUBS.md §9.gdnrec) e as densas W8A16.
As densas BF16 e a norma gated existente são compartilhadas. Os corpos são
selecionados por alvo + configuração do plano, nunca por identidade da sessão.
Sem GPU/Torch: só descritores, contagens e auditoria.

@package napkin.programas.gerador.runtime
@llmdoc Responsabilidades: planos por alvo (plano_gdn_u3, plano_gdn_rec_395), emissão da camada GDN
    (emitir_camada_gdn), PLE da camada 1 e conferência da lista U3 (`conferir_lista_u3`).
    `particionar_passo` devolve as faixas de lançamento e `tarefas_lista_inteira`.
    Os programas dos alvos CDNA não mudam com o gfx1151.
"""
import struct
from contextlib import contextmanager
from contextvars import ContextVar

from grafo.abi import (CORPO_BF16_PLE, CORPO_CONV_PLE_POOL, CORPO_GEMM_PLE_BF16, CORPO_NORMA_PLE,
                       CORPO_PLE_LITERAL, CORPO_PUBLICAR_PLE, CORPO_SNAPSHOT_PLE, CORPO_U3_FAIXA)
from grafo.abi import (CORPO_CONV_GDN_POOL, CORPO_COPIAR_ESTADO_GDN, CORPO_GDN_ATUALIZAR,
                       CORPO_GDN_FLA_CDNA4, CORPO_GDN_GATES_CDNA4, CORPO_GDN_GATE_BF16,
                       CORPO_GDN_PREPARAR, CORPO_GDN_RECONSTRUIR, CORPO_GEMM_GDN_DENSA,
                       CORPO_PUBLICAR_GDN)

from modelo.dimensoes_modelo import dimensao

_INTERVALO_ATENCAO, _CAMADAS = dimensao('INTERVALO_ATENCAO'), dimensao('CAMADAS')
CAMADAS_QSA = tuple(range(_INTERVALO_ATENCAO - 1, _CAMADAS, _INTERVALO_ATENCAO))
CAMADAS_GDN = tuple(i for i in range(_CAMADAS) if i not in CAMADAS_QSA)
GDN = dict(HK=dimensao('GDN_CABECAS_QK'), HV=dimensao('GDN_CABECAS_V'), DK=dimensao('GDN_DIM_CABECA'),
           DV=dimensao('GDN_DIM_CABECA'), C=dimensao('GDN_CANAIS_CONV'), QKVZ=dimensao('GDN_LINHA_PORTAS'),
           BA=2 * dimensao('GDN_CABECAS_V'), HIDDEN=dimensao('OCULTO'), VALUE=dimensao('GDN_DIM_V'), KERNEL=4)
# U3b (D-R32-1): o checkpoint servido mantém linear_attn BF16; o Original roda
# in_proj_qkvzba [16480,2560] = [qkv 10240 | z 6144 | b 48 | a 48] e out_proj BF16.
QZBA = dimensao('GDN_LINHAS_ENTRADA')
# R73: canais por tarefa da conv paralela (o Original lança B x 40 WGs de 256 canais).
CONV_BLOCO_R73 = 256
# CONV-FAIXA-FLA (gfx950, plano conv_estado_paralelo): canais por tarefa da conv FLA X15 (CORPO 6 iso5); a conta
# por canal é a mesma da tarefa inteira, só a partição de canais entre CTAs muda.
CONV_BLOCO_FLA = 256
EPS_BITS = struct.unpack('<I', struct.pack('<f', 1e-6))[0]
# P1 (opt-in da lista --cadeia-gdn-densa-larga): in_proj qkvzba M4-16 na ordem hipBLASLt
# em tarefas de 32 colunas (native/<alvo>/gdn_densa_larga_p1.h; 515 em vez de 1030 tarefas, uma onda do grid 912).
# Mesma conta por elemento; ausente = lista/SHA de antes.
_DENSA_LARGA = ContextVar('gdn_densa_larga_p1', default=False)


@contextmanager
def densa_larga_ativa(ativa):
    if type(ativa) is not bool:
        raise ValueError('gdn_densa_larga exige bool literal')
    tok = _DENSA_LARGA.set(ativa or _DENSA_LARGA.get())
    try:
        yield
    finally:
        _DENSA_LARGA.reset(tok)


# PROF-GDN (opt-in da lista --cadeia-gdn-fatias): no G2 (T4 fundido R84) o update de cada
# (request, head) vira 4 FATIAS de 32 colunas V (CORPO 9, ENTRADA_ISOLADA=3) e um GATE por (request, head)
# (CORPO 11, ENTRADA_ISOLADA=2, máscara do publisher + core + GDN_GATE lendo recorrencia.y); native/<alvo>/gdn_fatias_p3.h.
# Mesma conta por elemento; ausente = lista/SHA de antes.
_FATIAS = ContextVar('gdn_fatias_p3', default=False)


@contextmanager
def fatias_ativa(ativa):
    if type(ativa) is not bool:
        raise ValueError('gdn_fatias exige bool literal')
    tok = _FATIAS.set(ativa or _FATIAS.get())
    try:
        yield
    finally:
        _FATIAS.reset(tok)


_Z_TARDIO = ContextVar('gdn_z_tardio_p3', default=False)

# PACOTE-PLE (§158 #2; core --pacote-exato 1): conv do PLE em blocos de 640 canais (16 tarefas por request em vez de
# 4) e a publicação conv em PLE_FAIXAS_PUBLICAR tarefas por faixa de canais (pool na faixa VIRTUAL canal-major,
# disjunta entre as faixas; mesmo padrão das faixas virtuais da publicação GDN G2). Só na lista/plano: mesma conta por
# elemento (cópia pura, canais disjuntos). Ausente = lista/SHA de antes.
_PACOTE_PLE = ContextVar('pacote_ple', default=False)
PLE_BLOCO_CONV_PACOTE = 640
PLE_FAIXAS_PUBLICAR = 8


@contextmanager
def pacote_ple_ativo(ativo):
    if type(ativo) is not bool:
        raise ValueError('pacote_ple exige bool literal')
    tok = _PACOTE_PLE.set(ativo or _PACOTE_PLE.get())
    try:
        yield
    finally:
        _PACOTE_PLE.reset(tok)


@contextmanager
def z_tardio_ativo(ativo):
    if type(ativo) is not bool:
        raise ValueError('gdn_z_tardio exige bool literal')
    tok = _Z_TARDIO.set(ativo or _Z_TARDIO.get())
    try:
        yield
    finally:
        _Z_TARDIO.reset(tok)


# ESTADO-MORTO (P2 §158 #7, D-P5-21; opt-in da lista --cadeia-gdn-estado-morto): nas formas das fatias, cada FATIA
# lê o S do head direto de `reconstruir.inicial` (só LER: os PUBLICAR o leem em paralelo) e não grava o estado final, que ninguém lê (P2 §162). Sem gravação, o COPIAR
# inicial->estado fica sem uso e sai, e o buffer `recorrencia.estado` não é declarado nessas formas. Mesma conta por
# elemento (y/u/core/norm.saida/records/ckpt iguais). Ausente = lista/SHA de antes.
_ESTADO_MORTO = ContextVar('gdn_estado_morto', default=False)


@contextmanager
def estado_morto_ativo(ativo):
    if type(ativo) is not bool:
        raise ValueError('gdn_estado_morto exige bool literal')
    tok = _ESTADO_MORTO.set(ativo or _ESTADO_MORTO.get())
    try:
        yield
    finally:
        _ESTADO_MORTO.reset(tok)


# P4: as fatias ganham no target B1/B2 (M <= 8); no despacho dinâmico (fila) regrediam em B4+ (matriz P4, 2 rodadas:
# t4h +1,5/+2,1%, t5h +3,8/+4,0%, t6h +5,1/+3,3%). FRENTE-A-T4C0 item 2: no programa estático o B4 também entra
# (update de 57,4 µs por (r, h) em 6 912 tarefas no t4c0, OCUPACAO-MI300 §6); B3 e B5+ seguem sem as fatias até
# medidos. Seleção do corpo por forma: mesmos bits (as fatias não mudam a conta por elemento).
FATIAS_B = frozenset({1, 2, 4})


def fatias(p):
    """PROF-GDN: forma em que as fatias valem (G2 ativo no plano: T4 fundido R67 + publisher R73; B em FATIAS_B)."""
    return _FATIAS.get() and bool(p.get('gdn_g2')) and p['B'] in FATIAS_B


ESTADO_MORTO_B = 2


def estado_morto(p):
    """ESTADO-MORTO: forma em que a FATIA lê `reconstruir.inicial` e o COPIAR/`recorrencia.estado` saem.
    §166: só no B2 (target M8). No B1 a FATIA passaria a esperar o reconstruir f1/f2 direto (+0,05 ms no t1c0); lá a
    lista fica a da ref (o core decide pelo modo declarado do acesso 0)."""
    return _ESTADO_MORTO.get() and fatias(p) and p['B'] == ESTADO_MORTO_B
# P4-EPILOGO (opt-in da lista --cadeia-p4-conv-epilogo): com o G1 e a tarefa larga, a conv
# dos canais Q/K vai para o epílogo das 128 tarefas do in_proj que os produzem (native/<alvo>/gdn_conv_epilogo_p4.h) e a
# tarefa QK do G1 por (request, cabeça K) fica só com a norma L2 (CORPO 6, ENTRADA_ISOLADA 4). V/gates seguem G1.
# Ausente = lista/SHA de antes.
_P4_CONV_EPILOGO = ContextVar('gdn_p4_conv_epilogo', default=False)


@contextmanager
def p4_conv_epilogo_ativo(ativa):
    if type(ativa) is not bool:
        raise ValueError('p4_conv_epilogo exige bool literal')
    tok = _P4_CONV_EPILOGO.set(ativa or _P4_CONV_EPILOGO.get())
    try:
        yield
    finally:
        _P4_CONV_EPILOGO.reset(tok)


def densa_larga(m, n, k, ordem_hipblaslt):
    """P1: forma em que a tarefa larga (32 colunas) vale (espelha contrato_gemm_gdn_densa, quantidade 32)."""
    return (_DENSA_LARGA.get() and ordem_hipblaslt and (n, k) == (QZBA, 2560) and m <= 16
            and densa_ordem_fechada(m, n, k))


# LADRILHO (P4, opt-in da lista --cadeia-p4ld-inproj VARIANTE; exige a densa larga): no grid 608 as 515 tarefas de
# 32 colunas do in_proj deixam 93 CTAs ociosas e o caminho crítico passa pelas tiles q/k (colunas 0..4095, conv
# qk), que disputam a banda com as 387 tarefas v/z/b/a. Cada variante dá faixas (lo, hi, colunas por tarefa) que
# substituem o 32 do plano largo: 16 = corpo R68 de 16 colunas; 64 = duas metades do corpo largo (core
# --p4ld-inproj64). Mesma cadeia MFMA 16x16x16 e mesma soma p0+p1 por elemento: só muda quantas tiles cada tarefa
# cobre. Ausente = lista/SHA de antes.
LADRILHO_INPROJ = {
    'qk16': ((0, 4096, 16),),                       # 256 + 259 = 515 -> 643 tarefas
    'qkv16': ((0, 10240, 16),),                     # 835
    'z64': ((10240, 16384, 64),),                   # 419 (z fora do caminho crítico, menos tarefas/cercas)
    'qk16z64': ((0, 4096, 16), (10240, 16384, 64)),  # 547
    'vz64': ((4096, 16384, 64),),                   # 323
    'v64': ((4096, 10240, 64),),                    # 419
    'qkvz64': ((0, 16384, 64),),                    # 259 (+ b/a em 3 de 32)
}
LADRILHO_INPROJ_64 = frozenset(v for v, fx in LADRILHO_INPROJ.items() if any(q == 64 for _, _, q in fx))
_LADRILHO_INPROJ = ContextVar('ladrilho_inproj_p4', default=None)


@contextmanager
def ladrilho_inproj_ativo(variante):
    if variante is not None and variante not in LADRILHO_INPROJ:
        raise ValueError('Variante LADRILHO do in_proj inválida: %r' % (variante,))
    tok = _LADRILHO_INPROJ.set(variante or _LADRILHO_INPROJ.get())
    try:
        yield
    finally:
        _LADRILHO_INPROJ.reset(tok)


def faixas_densa(m, n, k, ordem_hipblaslt, *, grid=None):
    """Faixas disjuntas da densa GDN; o in_proj largo cabe numa onda do grid operacional.

    @param m: linhas (tokens)
    @param n: colunas da saída
    @param k: K da densa
    @param ordem_hipblaslt: ordem Original do hipBLASLt pedida (gfx942/gfx950)
    @param grid: grid operacional (None = o do alvo resolvido)
    @return: list de (coluna, colunas)
    @throws ValueError: ladrilho acima do grid ou grid inválido
    @llmdoc PORTE-395: no alvo com recorte (gfx1151) as larguras são as do contrato da §9.gdnrec
        (PORTE-GFX1151-STUBS.md, tabela de recorte em runtime/recorte_grid.py): o in_proj em faixas fixas de colunas
        pelo M (160 até M 16, 208 até 32, 256 até 64, medidas na INTEG) e o out_proj em ondas x grid_programa faixas,
        ou 64 colunas acima de M 32 (out64 medido); sem a ordem Original nem os ladrilhos do MI300. Nos alvos CDNA, o
        plano de antes.
    """
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte
    rc = recorte_do_alvo()
    if rc is not None:
        if n == QZBA:
            largura = next(q for teto, q in rc['gdn_in_proj']['colunas'] if m <= teto)
            return [(col, min(largura, n - col)) for col in range(0, n, largura)]
        cfg = rc['gdn_out_proj']
        if m > cfg['m_largo']:
            return [(col, min(cfg['colunas_largo'], n - col)) for col in range(0, n, cfg['colunas_largo'])]
        return faixas_recorte(n, grid_do_recorte() if grid is None else grid, ondas=cfg['ondas'],
                              alinhamento=cfg['alinhamento'])
    if not densa_larga(m, n, k, ordem_hipblaslt):
        return [(col, 16) for col in range(0, n, 16)]
    if grid is None:
        from runtime.alvo_gpu import resolver_alvo
        grid = resolver_alvo().grid_padrao
    if type(grid) is not int or grid <= 0:
        raise ValueError('Grid operacional GDN deve ser inteiro positivo')
    v = _LADRILHO_INPROJ.get()
    # No grid 512, o ladrilho z64 reduz 515 para 419 tarefas sem alterar Q/K
    # (nem a conv no epílogo).
    faixas = LADRILHO_INPROJ[v or 'z64'] if grid < 515 else LADRILHO_INPROJ[v] if v else ()
    r, col = [], 0
    while col < n:
        q = next((q for lo, hi, q in faixas if lo <= col < hi), 32)
        r.append((col, q))
        col += q
    if grid < 515 and len(r) > grid:
        raise ValueError('Ladrilho in_proj GDN excede o grid operacional (%d > %d)' % (len(r), grid))
    return r

LIMITES_U3 = {
    'etapa': 'U3-GDN-camada-linear-lista-unica',
    'inclui': ['HC U2 completo (norma/down/ativar/up/misturar/inject/injetar) das 97 fronteiras target (+3 draft)',
               '36 camadas GDN de decode: GEMM densa BF16 qkvzba/out (CORPO4, corpo lane16 de produção; '
               'U3b, D-R32-1: substitui QUANT/GEMM PTPC e ba separado, CORPO 3/5 retirados), '
               'conv1d causal com pool BF16 por slot vivo (CORPO6), GDN_PREPARAR (CORPO7), '
               'GDN_RECONSTRUIR Native (CORPO8), COPIAR S_h (CORPO12), GDN_ATUALIZAR MACDECAY T4 (CORPO9), '
               'PUBLICAR records/checkpoint/saída (CORPO10, porta do publisher Triton), GDN_GATE BF16 (CORPO11)'],
    'fronteiras_externas': {
        'QSA': 'bloco attn das camadas 3,7,...,47 (12) e do draft (camada lógica 48): `<alias>.bloco.saida` '
               'continua buffer de entrada readonly (Original/children QSA atuais) — U4',
        'MoE': 'bloco mlp das 48 camadas e do draft: `<alias>.bloco.saida` entrada readonly — U5',
        'PLE': 'dentro da lista desde U3b (CORPO 13..19, emitir_ple_camada1); fronteira só com ple=False',
        'saida': 'mixer final já na lista HC; norma final/lm_head/argmax/MTP controle fora',
        'commit': 'write_pos/aceites/rollback continuam do ModelRunner Original (o publisher não avança cursor)'},
    'formas': 'decode B1-8 requests x T1/T4 tokens (M=B*T<=32), HK16/HV48/DK=DV128, conv K4 C10240 L3/6, CAP>=2T',
    'perfil_update': 'por forma: T4 = MACDECAY (decay exp2, predição e output em árvore, output MAC, gating log '
                     'FMA); T1 = ReplaySSM T1_TILED records (CORPO 9 com 15 acessos, CAP16, checkpoint F32), '
                     'selecionado pela forma da tarefa (U3b)',
    'estado': 'pool conv, checkpoint, records k/u/g, S_h e estado de trabalho: versões ordenadas por '
              'dependência direta (RAW/WAR/WAW); acessos indiretos por slot declaram o pool inteiro e '
              'serializam os requests da camada',
    'reuso_arena': False, 'writer_unico_ativacoes': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}


def densa_ordem_fechada(m, n, k):
    """R45: formas com a ordem hipBLASLt Original fechada (espelha mi350::gdn_densa_ordem_fechada)."""
    if (n, k) == (2560, 6144):
        return 1 <= m <= 8 or (m <= 32 and m % 4 == 0)
    return (n, k) == (QZBA, 2560) and 4 <= m <= 32 and m % 4 == 0


def plano_gdn_u3(*, requests, tokens_request, cap=16, slots=None, conv_l=6, conv_layout=0,
                 ckpt_dtype='f32', ptpc_preshuffled=False, densa_ordem_hipblaslt=False,
                 atualizar_t4_fundido=False, conv_estado_paralelo=False,
                 conv_prep_fundido=False, gdn_g2=False, alvo=None, replayssm=True, indices_largura=None):
    """Plano de forma da camada GDN do alvo.

    @param requests: requisições B
    @param tokens_request: tokens por requisição T
    @param cap: registros do ReplaySSM por estado (CAP)
    @param slots: slots do pool (None = B)
    @param alvo: 'gfx942' | 'gfx950' | 'gfx1151' | None (= gfx942)
    @param replayssm: True = ReplaySSM (gfx942; exato no gfx1151); False = FLA do gfx950
    @return: dict do plano (chave 'update' escolhe o emissor)
    @throws ValueError: forma ou opção fora do contrato do alvo
    @llmdoc O novo contrato só é selecionado por alvo + configuração explícita do Original, nunca pelo pool de uma
        sessão nem pelo número de bindings. PORTE-395: no gfx1151 a GDN é a recorrência integrada com estado ReplaySSM
        exato (PORTE-GFX1151-STUBS.md §9.gdnrec, plano_gdn_rec_395); as demais opções do MI300 são recusadas.
    """
    if type(replayssm) is not bool or alvo not in (None, 'gfx942', 'gfx950', 'gfx1151'):
        raise ValueError('GDN exige alvo conhecido e replayssm bool literal')
    if alvo == 'gfx1151':
        if (replayssm is not True or indices_largura is not None or conv_l != 6 or conv_layout != 0
                or ckpt_dtype != 'f32' or ptpc_preshuffled is not False
                or any(x is not False for x in (densa_ordem_hipblaslt, atualizar_t4_fundido, conv_estado_paralelo,
                                                conv_prep_fundido, gdn_g2))):
            raise ValueError('GDN gfx1151 é a recorrência ReplaySSM exata da §9.gdnrec, sem opções do MI300 nem '
                             'tabela FLA')
        return plano_gdn_rec_395(requests=requests, tokens_request=tokens_request, cap=cap, slots=slots)
    if replayssm is False:
        slots = requests if slots is None else slots
        if (alvo != 'gfx950' or type(requests) is not int or type(tokens_request) is not int
                or type(slots) is not int or type(indices_largura) is not int
                or not 1 <= requests <= 8 or tokens_request not in (1, 4)
                or requests * tokens_request > 32 or not requests <= slots <= 65536
                or not tokens_request <= indices_largura <= 4 or type(conv_l) is not int or conv_l != 6
                or type(conv_layout) is not int or conv_layout not in (0, 1)
                or type(cap) is not int or cap != 16 or ckpt_dtype != 'f32'
                or type(densa_ordem_hipblaslt) is not bool or ptpc_preshuffled is not False
                or type(conv_estado_paralelo) is not bool
                or any(type(flag) is not bool or flag for flag in
                       (atualizar_t4_fundido, conv_prep_fundido, gdn_g2))):
            raise ValueError('GDN FLA gfx950 exige B1-8 x T1/T4, índices [B,I] I>=T<=4, '
                             'pool conv L6 e sem opções ReplaySSM/G1/G2')
        return dict(B=requests, T=tokens_request, M=requests * tokens_request, slots=slots,
                    L=6, layout=conv_layout, indices_largura=indices_largura,
                    update='FLA_CDNA4', alvo='gfx950',
                    **({'densa_ordem_hipblaslt': True} if densa_ordem_hipblaslt else {}),
                    # CONV-FAIXA-FLA: conv_estado_paralelo no gfx950 = conv FLA por faixa de CONV_BLOCO_FLA canais
                    # (pool/saída em faixas virtuais por canal). Ausente = lista/SHA de antes.
                    **({'conv_estado_paralelo': True, 'conv_bloco': CONV_BLOCO_FLA} if conv_estado_paralelo else {}),
                    **GDN)
    if alvo == 'gfx950' or indices_largura is not None:
        raise ValueError('GDN gfx950 não admite ReplaySSM; gfx942 não usa tabela FLA')
    vals = (requests, tokens_request, cap, conv_l, conv_layout)
    if (any(type(x) is not int for x in vals) or ptpc_preshuffled is not False
            or type(densa_ordem_hipblaslt) is not bool or type(atualizar_t4_fundido) is not bool
            or type(conv_estado_paralelo) is not bool or type(conv_prep_fundido) is not bool
            or type(gdn_g2) is not bool
            or conv_prep_fundido and not conv_estado_paralelo
            or gdn_g2 and not (atualizar_t4_fundido and conv_estado_paralelo)):
        # U3b (D-R32-1): densas BF16; o layout PTPC preshuffled não existe mais no composto.
        raise ValueError('Plano GDN U3 exige inteiros/bool literais')
    slots = requests if slots is None else slots
    T = tokens_request
    if (not 1 <= requests <= 8 or T not in (1, 4) or requests * T > 32 or type(slots) is not int
            or not requests <= slots <= 65536 or not 2 * T <= cap <= 256 or conv_l not in (3, 6)
            or T + 2 > conv_l or conv_layout not in (0, 1) or ckpt_dtype not in ('f32', 'bf16')):
        raise ValueError('GDN U3 admite B1-8 x T1/T4 (M<=32), CAP>=2T, conv L3/6 com T+2<=L')
    if T == 1 and (cap != 16 or ckpt_dtype != 'f32'):
        # O Original decode T1 roda ReplaySSM T1_TILED; o corpo Native equivalente
        # (records, CAP16, checkpoint F32) é o único admitido para T1 no composto.
        raise ValueError('GDN U3 T1 exige o UPDATE T1 tiled records: CAP16 e checkpoint F32')
    bh = max(16, 1 << (cap - T - 1).bit_length())
    return dict(B=requests, T=T, M=requests * T, CAP=cap, BH=bh, slots=slots, L=conv_l,
                update='T1_TILED_RECORDS' if T == 1 else 'MACDECAY_T4',
                layout=conv_layout, ckpt_dtype=ckpt_dtype, preshuffled=ptpc_preshuffled,
                **({'densa_ordem_hipblaslt': True} if densa_ordem_hipblaslt else {}),
                # R67: T4 com os 4 tokens numa tarefa por (request, head), estado em registradores (CORPO 9,
                # 11 acessos); T1 segue o tiled records. Ausente = lista de antes.
                **({'atualizar_t4_fundido': True} if atualizar_t4_fundido and T == 4 else {}),
                # R73 (só desempenho; core --conv-estado-paralelo): conv por faixa de CONV_BLOCO_R73 canais e
                # publisher por (request, head), pools nas faixas virtuais por request (guarda de slots
                # distintos no device). Ausente = lista/SHA de antes.
                **({'conv_estado_paralelo': True, 'conv_bloco': CONV_BLOCO_R73} if conv_estado_paralelo else {}),
                # G1 (R73; core --gdn-conv-prep-fundido): conv + GDN_PREPARAR fundidos por cabeça (16 tarefas QK
                # + 24 tarefas V/gates por request), sobre as faixas virtuais R73. Ausente = lista/SHA de antes.
                **({'conv_prep_fundido': True} if conv_prep_fundido else {}),
                # G2 (R84; core --gdn-g2): no T4 fundido, a saída BF16 mascarada e o GDN_GATE entram na tarefa
                # do update (r,h) e o publisher R73 fica só com o estado (records/checkpoint). Exige o T4 fundido
                # e o publisher por head R73; T1 segue igual. Ausente = lista/SHA de antes.
                **({'gdn_g2': True} if gdn_g2 and atualizar_t4_fundido and T == 4 else {}),
                **GDN)


def p4_conv_epilogo_plano(p):
    """P4-EPILOGO vale com o G1 e a tarefa larga do in_proj (espelha p4_densa_conv_descritor: M = B*T em 4..16)."""
    return bool(_P4_CONV_EPILOGO.get() and p.get('conv_prep_fundido') and p['M'] <= 16
                and densa_larga(p['M'], QZBA, 2560, bool(p.get('densa_ordem_hipblaslt'))))


def tarefas_gdn_por_camada(p):
    """Contagem estática por camada GDN (sem FIM).

    @param p: plano de plano_gdn_u3
    @return: dict classe -> tarefas, com 'total'
    @llmdoc gfx1151 (§9.gdnrec): in_proj, B·16 CONV-QK, B·192 COLUNAS, B·48 PORTA e out_proj.
    """
    M, B, b16 = p['M'], p['B'], (p['M'] + 15) // 16
    if p.get('update') == UPDATE_REC_395:  # §9.gdnrec: 256 tarefas de recorrência por requisição
        r = {'GEMM_qkvzba': len(faixas_densa(M, QZBA, 2560, False)), 'CONV': B * p['HK'],
             'GDN_ATUALIZAR': B * p['HV'] * 4, 'GDN_GATE': B * p['HV'],
             'GEMM_out': len(faixas_densa(M, 2560, p['HV'] * p['DV'], False))}
        r['total'] = sum(r.values())
        return r
    if p.get('update') == 'FLA_CDNA4':
        r = {'GEMM_qkvzba': len(faixas_densa(M, QZBA, 2560, bool(p.get('densa_ordem_hipblaslt')))),
             'CONV': B * (p['C'] // p['conv_bloco'] if p.get('conv_estado_paralelo') else 1), 'GDN_PREPARAR': 1, 'GDN_RECONSTRUIR': 0, 'COPIAR_ESTADO': 0,
             'GDN_ATUALIZAR': 4 * B * p['HV'], 'PUBLICAR': 0,
             'GDN_GATE': B * p['HV'], 'GEMM_out': 2560 // 16}
        r['total'] = sum(r.values())
        return r
    r73 = p.get('conv_estado_paralelo', False)
    g1 = p.get('conv_prep_fundido', False)
    r = {'GEMM_qkvzba': len(faixas_densa(M, QZBA, 2560, bool(p.get('densa_ordem_hipblaslt')))),
         'CONV': B * (40 if g1 else p['C'] // p['conv_bloco'] if r73 else 1), 'GDN_PREPARAR': 0 if g1 else M,
         'GDN_RECONSTRUIR': 480 * B, 'COPIAR_ESTADO': 0 if estado_morto(p) else 48 * B,
         'GDN_ATUALIZAR': 48 * (4 * B if fatias(p) else B if p.get('atualizar_t4_fundido') else M),
         'PUBLICAR': B * (p['HV'] if r73 else 1),
         'GDN_GATE': 48 * B if fatias(p) else 0 if p.get('gdn_g2') else 48 * M, 'GEMM_out': 2560 // 16}
    r['total'] = sum(r.values())
    return r


def _gemm_densa(c, nome, x, w, y, *, m, n, k, ordem_hipblaslt=False, tardias=None, epilogo_conv=None):
    """Mesma forma de tarefa do grafo_densas_norma_gdn BF16 de produção: 16 colunas, todas as M linhas.
    R45: ordem_hipblaslt pede ENTRADA_ISOLADA=1 (ordem hipBLASLt Original) nas formas fechadas.
    PROF-GDN: `tardias` = (c0, c1) faixa de colunas cujos tiles dependem (só ordem na lista) do tile i das colunas
    iniciais, para que os tiles do caminho crítico não dividam a banda com eles."""
    from grafo.descritores import Acesso, Modo, Opcode
    extra = {'ENTRADA_ISOLADA': 1} if ordem_hipblaslt and densa_ordem_fechada(m, n, k) else {}
    # P1: N16480 = 515 x 32; LADRILHO: faixas de 16/64 dentro das de 32 (faixas_densa)
    fx = faixas_densa(m, n, k, ordem_hipblaslt)
    if tardias and len({q for _, q in fx}) != 1 and _LADRILHO_INPROJ.get() is not None:
        raise ValueError('PROF-GDN z tardio exige faixas uniformes do in_proj (sem --cadeia-p4ld-inproj)')
    # No grid 512 a mistura automática z64 ancora a primeira coluna de cada tile
    # no mesmo índice Q/K de 32 colunas do plano original; só a ordem muda.
    def ancora_tardia(col, q):
        largura = 32 if _LADRILHO_INPROJ.get() is None and q == 64 else q
        return ids[(col - tardias[0]) // largura]
    # P4-EPILOGO: epilogo_conv(col) -> (acessos extras, parâmetros extras) nas tarefas Q/K, ou None. A conv no epílogo
    # supõe a tarefa larga de 32 colunas (lane -> linhas do corpo P1): incompatível com faixas LADRILHO de outra largura.
    ep = (lambda col: None) if epilogo_conv is None else epilogo_conv
    ids = []
    for col, q in fx:
        e = ep(col)
        if e is not None and q != 32:
            raise ValueError('P4-EPILOGO exige tarefas de 32 colunas no Q/K do in_proj (incompatível com '
                             '--cadeia-p4ld-inproj de outra largura nessas colunas)')
        deps = (ancora_tardia(col, q),) if tardias and tardias[0] <= col < tardias[1] else ()
        ids.append(c.tarefa('%s.tile.%d' % (nome, col // 16), Opcode.GEMM, inicio=col, quantidade=q,
                            acessos=(Acesso(x.id, Modo.LER, 0, m * k), Acesso(w.id, Modo.LER, col * k, q * k))
                            + tuple(Acesso(y.id, Modo.GRAVAR, r * n + col, q) for r in range(m))
                            + (e or ((), {}))[0],
                            dependencias=deps,
                            parametros={'M': m, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_GDN_DENSA, **extra,
                                        **(e or ((), {}))[1]}).id)
    return ids


def _emitir_camada_gdn_cdna4(c, prefixo, mixed, saida, p):
    """Gfx950 sem ReplaySSM: conv pool L6, gates e FLA VK por token.

    Os acessos virtuais à VK particionam (hv, bloco V, request), não os slots físicos:
    índices GPU só são conhecidos no replay. O pool conv é declarado inteiro para
    serializar requests potencialmente aliased; o construtor infere as dependências
    DIRETAS entre todos os pares de requests das faixas sobrepostas.
    DEF-FLA-NORMA: a FLA declara a VK na faixa virtual do seu request ((hv*4+bloco)*S+r)*4096
    e o core só nas T linhas r*T..r*T+T-1; os controles recusam alias de slots entre requests
    ativos e exigem cu[r] = r*T (linhas físicas do request dentro da faixa declarada), então
    as requests não têm aresta entre si e rodam em paralelo. A norma é uma tarefa por
    (request, cabeça V) com as T linhas (desenho do MI300; duas waves, linhas w e w+2).
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    B, T, M, S, I, C, HV, V = (p['B'], p['T'], p['M'], p['slots'], p['indices_largura'],
                              p['C'], p['HV'], p['DV'])
    if (p.get('alvo') != 'gfx950' or p.get('L') != 6 or p.get('update') != 'FLA_CDNA4'
            or mixed.forma != (M, 2560) or saida.forma != (M, 2560)
            or mixed.dtype != 'bf16' or saida.dtype != 'bf16'
            or saida.categoria in ('peso', 'entrada')):
        raise ValueError('Fronteira GDN FLA gfx950 exige plano e mixed/saída M x 2560 BF16')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    w_in = b('in_proj_qkvzba.weight', (QZBA, 2560), 'bf16', 'peso')
    w_conv = b('conv1d.weight', (C, 4), 'bf16', 'peso')
    a_log = b('A_log', (HV,), 'bf16', 'peso')
    dt_bias = b('dt_bias', (HV,), 'bf16', 'peso')
    w_norm = b('norm.weight', (V,), 'bf16', 'peso')
    w_out = b('out_proj.weight', (2560, HV * V), 'bf16', 'peso')
    pool_conv = b('conv_state', (S, C, 6) if p['layout'] == 0 else (S, 6, C), 'bf16', 'estado')
    pool_vk = b('fla.state', (S, HV, V, p['DK']), 'f32', 'estado')
    cu = b('cu_seqlens', (B + 1,), 'i32', 'entrada')
    indice_out = b('fla.indices_out', (B, I), 'i32', 'entrada')
    indice_in = b('fla.indices_in', (B, I), 'i32', 'entrada')
    conv_out = b('conv.slot_out', (B,), 'i32', 'entrada')
    conv_in = b('conv.slot_in', (B,), 'i32', 'entrada')
    aceitos = b('conv.num_accepted', (B,), 'i32', 'entrada')
    qkvz = b('qkvzba', (M, QZBA), 'bf16')
    conv_y = b('conv.saida', (M, C), 'bf16')
    g = b('fla.g', (M, HV), 'f32')
    beta = b('fla.beta', (M, HV), 'bf16')
    core = b('core_attn_out', (M, HV, V), 'bf16')
    normed = b('norm.saida', (M, HV * V), 'bf16')
    t0 = len(c.tarefas)
    ordem = p.get('densa_ordem_hipblaslt', False)
    _gemm_densa(c, prefixo + '.in_proj_qkvzba', mixed, w_in, qkvz, m=M, n=QZBA, k=2560,
                ordem_hipblaslt=ordem)
    conv_ids = []
    conv_faixas = []  # (request, c0) de cada conv_ids[k]
    nb = p['conv_bloco'] if p.get('conv_estado_paralelo') else C
    if B > S:
        raise ValueError('Conv FLA gfx950 exige B <= slots (pool na faixa virtual do request)')
    for r in range(B):
        # Ordem de controles deste modo: OUT antes de IN (inversa da conv ReplaySSM).
        # O kernel consulta cu e toca fisicamente somente a janela ativa.
        # CONV-FAIXA-FLA (nb < C): uma tarefa por faixa de nb canais; pool em coordenadas VIRTUAIS por canal
        # (pool [C/nb][S,nb,6] -> c0*S*6), versão por request ordenada por dependência direta entre as tarefas da
        # mesma faixa. RESTANTES-AUD: saída na faixa virtual request-major [B][C][T] -> (r*C+c0)*T, nb*T (as linhas
        # do request r são [cu[r],cu[r+1]), disjuntas entre requests), para a FLA depender só das faixas que lê.
        # DEF-MI300X: pool na faixa VIRTUAL do request (r*C+c0)*6, nb*6 (como a R73 do gfx942): disjunta entre requests,
        # sem a série conv.req0 -> conv.req1 da mesma faixa (t2c0: 2 nós de conv por camada no CP, contra 1 no MI300X).
        # Seguro porque controles_conv_validos recusa slot OUT de um request ativo igual ao OUT ou ao IN de outro ativo
        # (device e HOST), e o pool físico só é tocado nos slots do próprio request; exige B <= slots.
        for c0 in range(0, C, nb):
            parte = nb < C
            task = c.tarefa('%s.conv.req%d' % (prefixo, r) + ('.c%d' % c0 if parte else ''), Opcode.CONVOLUCAO,
                     requisicao=r, inicio=c0, quantidade=nb,
                     acessos=(A(qkvz.id, Modo.LER, 0, M * QZBA), A(w_conv.id, Modo.LER, 0, C * 4),
                              A(pool_conv.id, Modo.LER_GRAVAR, (r * C + c0) * 6, nb * 6),
                              A(conv_y.id, Modo.GRAVAR, (r * C + c0) * T, nb * T), A(conv_out.id, Modo.LER, 0, B),
                              A(conv_in.id, Modo.LER, 0, B), A(aceitos.id, Modo.LER, 0, B),
                              A(cu.id, Modo.LER, 0, B + 1)),
                     parametros={'M': M, 'PARTES': B, 'CONTEXTO': T, 'TAMANHO': 6, 'DIM': QZBA,
                                 'CANAIS': C, 'KERNEL': 4, 'DILATACAO': 1, 'GRUPOS': p['layout'],
                                 'LOTE_BUFFER': S, 'ENTRADA_ISOLADA': 5, 'CORPO': CORPO_CONV_GDN_POOL})
            conv_ids.append(task.id)
            conv_faixas.append((r, c0))
    # Novo CORPO5 produz SOMENTE gates; Q/K/V permanecem BF16 intercalados
    # em conv.saida [M,10240] (offsets Q=0,K=2048,V=4096, stride=10240).
    c.tarefa(prefixo + '.gates', Opcode.GDN_PREPARAR, inicio=0, quantidade=M * HV,
             acessos=(A(qkvz.id, Modo.LER, 0, M * QZBA), A(a_log.id, Modo.LER, 0, HV),
                      A(dt_bias.id, Modo.LER, 0, HV), A(g.id, Modo.GRAVAR, 0, M * HV),
                      A(beta.id, Modo.GRAVAR, 0, M * HV)),
             parametros={'M': M, 'HEADS_V': HV, 'CORPO': CORPO_GDN_GATES_CDNA4})
    QK, DK = p['HK'] * p['DK'], p['DK']
    for r in range(B):
        for h in range(HV):
            ih = h // (HV // p['HK'])
            for bloco in range(4):
                # DEF-FLA-NORMA: os acessos 8+j ao core são as T linhas do request (r*T+j); a execução só escreve
                # [cu[r],cu[r+1]) (cu[r] = r*T conferido nos controles) e zera a cauda [cu[B],M) da própria faixa.
                core_por_linha = tuple(A(core.id, Modo.GRAVAR, (r * T + j) * HV * V + h * V + bloco * 32, 32)
                                       for j in range(T))
                # RESTANTES-AUD: q/k da cabeça K ih e as 32 colunas v do bloco, só do request r (faixas virtuais
                # request-major da conv); depende só das convs do request r que gravam essas faixas.
                lidas = ((ih * DK, DK), (QK + ih * DK, DK), (2 * QK + h * V + bloco * 32, 32))
                qkv = [A(conv_y.id, Modo.LER, (r * C + c0) * T, n * T) for c0, n in lidas]
                deps = tuple(conv_ids[k] for k, (rr, f0) in enumerate(conv_faixas)
                             if rr == r and any(f0 < c0 + n and c0 < f0 + nb for c0, n in lidas))
                c.tarefa('%s.fla.req%d.h%d.v%d' % (prefixo, r, h, bloco), Opcode.GDN_ATUALIZAR,
                         requisicao=r, cabeca=h, inicio=bloco * 32, quantidade=32,
                         acessos=(qkv[0], A(g.id, Modo.LER, 0, M * HV),
                                  A(beta.id, Modo.LER, 0, M * HV),
                                  A(pool_vk.id, Modo.LER_GRAVAR, ((h * 4 + bloco) * S + r) * 4096, 4096),
                                  A(cu.id, Modo.LER, 0, B + 1), A(indice_out.id, Modo.LER, 0, B * I),
                                  A(indice_in.id, Modo.LER, 0, B * I), A(aceitos.id, Modo.LER, 0, B))
                         + core_por_linha + tuple(qkv[1:]), dependencias=deps,
                         parametros={'M': M, 'PARTES': B, 'TAMANHO': T, 'CONTEXTO': I,
                                     'LOTE_BUFFER': S, 'DIM_K': p['DK'], 'DIM_V': V,
                                     'HEADS_K': p['HK'], 'HEADS_V': HV,
                                     'CORPO': CORPO_GDN_FLA_CDNA4})
    # DEF-FLA-NORMA: uma tarefa por (request, cabeça V) com as T linhas do request (desenho do MI300; 4x menos tarefas
    # em T4). Acessos: core das T linhas, z das T linhas, peso, norm.saida das T linhas. Em T1 é a tarefa de 4 acessos
    # de antes; em T4 o corpo próprio do gfx950 (mesma conta por linha do CORPO 11 R54).
    for r in range(B):
        rows = range(r * T, r * T + T)
        for h in range(HV):
            c.tarefa('%s.norm.r%d.h%d' % (prefixo, r * T, h), Opcode.GDN_GATE,
                     requisicao=r, cabeca=h, quantidade=V,
                     acessos=(tuple(A(core.id, Modo.LER, row * HV * V + h * V, V) for row in rows)
                              + tuple(A(qkvz.id, Modo.LER, row * QZBA + C + h * V, V) for row in rows)
                              + (A(w_norm.id, Modo.LER, 0, V),)
                              + tuple(A(normed.id, Modo.GRAVAR, row * HV * V + h * V, V) for row in rows)),
                     parametros={'EPS_BITS': EPS_BITS, 'CORPO': CORPO_GDN_GATE_BF16,
                                 **({'TAMANHO': T} if T > 1 else {})})
    _gemm_densa(c, prefixo + '.out_proj', normed, w_out, saida, m=M, n=2560,
                k=HV * V, ordem_hipblaslt=ordem)
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'estados': [pool_conv.id, pool_vk.id]}


# PORTE-395 §9.gdnrec: recorrência integrada da GDN no gfx1151 (native/gfx1151/gdn_recorrencia_w8a16.h), estado
# ReplaySSM exato. T admitidos (decode T <= 4 nos modos 0/1, prefill modo 2), CAP fixo do anel de registros, ENTRADA
# das três formas e o CORPO 4 W8A16 do in_proj/out_proj (§8).
T_REC_395 = (1, 4, 16, 32, 64)
CAP_REC_395 = 16
ENTRADA_REC_395 = 7
UPDATE_REC_395 = 'REC_EXATO_395'


def plano_gdn_rec_395(*, requests, tokens_request, cap=CAP_REC_395, slots=None):
    """Plano da camada GDN do gfx1151: recorrência integrada com estado ReplaySSM exato (§9.gdnrec).

    @param requests: requisições B (as posições 0..B-1 dos buffers de estado; sem indireção de slot)
    @param tokens_request: tokens por requisição T em T_REC_395
    @param cap: registros por estado (CAP_REC_395; CAP >= 2T vale para T <= 4, e o prefill T > 4 é o modo 2)
    @param slots: slots do PLE (None = B); a GDN não tem slots
    @return: dict do plano com update = UPDATE_REC_395
    @throws ValueError: forma fora do contrato (M = B·T <= 64, T em T_REC_395, CAP 16)
    @llmdoc Contrato para F6 da §9.gdnrec (PORTE-GFX1151-STUBS.md, INTEG rodada 2): in_proj W8A16 com saída F32 na
        ordem qkv|z|b|a, CONV-QK (B·16), COLUNAS (B·48·4), PORTA (B·48) e out_proj W8A16; 256 tarefas de recorrência
        por requisição.
    """
    slots = requests if slots is None else slots
    if (any(type(x) is not int for x in (requests, tokens_request, cap, slots)) or not 1 <= requests <= 64
            or tokens_request not in T_REC_395 or requests * tokens_request > 64 or cap != CAP_REC_395
            or not requests <= slots <= 65536):
        raise ValueError('GDN gfx1151 (§9.gdnrec) exige M = B·T <= 64, T em %s e CAP %d' % (T_REC_395, CAP_REC_395))
    return dict(B=requests, T=tokens_request, M=requests * tokens_request, CAP=cap, slots=slots,
                update=UPDATE_REC_395, alvo='gfx1151', **GDN)


def _gemm_w8a16_395(c, nome, x, w, s, y, *, m, n, k):
    """Tarefas do CORPO 4 W8A16 (§8): x, peso INT8 (binding FP8 de 1 B), escala F32 [N] e as M linhas da saída.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param x: ativação [M][K]
    @param w: peso INT8 [N][K] (dtype fp8, largura de 1 byte)
    @param s: escala F32 [N] por linha de saída
    @param y: saída [M][N] (F32 no in_proj; BF16 ou F32 no out_proj)
    @param m: linhas
    @param n: colunas da saída
    @param k: K
    @return: list de ids das tarefas
    @llmdoc 3 + M acessos, as faixas de faixas_densa (larguras do contrato da §9.gdnrec); o dtype da saída é o do
        binding (o corpo aceita BF16 ou F32 nas quatro formas N × K de gdn_densa_w8a16.h).
    """
    from grafo.descritores import Acesso, Modo, Opcode
    ids = []
    for col, q in faixas_densa(m, n, k, False):
        ids.append(c.tarefa('%s.tile.%d' % (nome, col // 16), Opcode.GEMM, inicio=col, quantidade=q,
                            acessos=(Acesso(x.id, Modo.LER, 0, m * k), Acesso(w.id, Modo.LER, col * k, q * k),
                                     Acesso(s.id, Modo.LER, col, q))
                            + tuple(Acesso(y.id, Modo.GRAVAR, r * n + col, q) for r in range(m)),
                            parametros={'M': m, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_GDN_DENSA}).id)
    return ids


def _emitir_camada_gdn_rec_395(c, prefixo, mixed, saida, p):
    """Camada GDN do gfx1151: in_proj W8A16 -> CONV-QK -> COLUNAS -> PORTA -> out_proj W8A16 (§9.gdnrec).

    @param c: construtor do grafo
    @param prefixo: alias da camada (model.layers.N.linear_attn)
    @param mixed: entrada BF16 [M][2560]
    @param saida: saída [M][2560]: BF16 (§9.gdnrec) ou F32 (fronteira do HC W8A16, item A1 do PLANO-PORTE-395)
    @param p: plano de plano_gdn_rec_395
    @return: dict com prefixo, faixa de tarefas, saída e estados
    @throws ValueError: plano ou fronteira fora do contrato
    @llmdoc O combine + norma do HC W8A16 (§9.qsahc) lê a saída do bloco em F32; com o HC W8A16 o out_proj grava F32,
        a forma do item A1 do plano (out_proj publicando F32 como o in_proj), aceita pelo core desde o DEVICE-SERVE.
        Os acessos seguem a ordem e os spans do "Contrato para F6" da §9.gdnrec; as dependências saem dos spans
        (o construtor infere RAW/WAR/WAW). Estado por camada (categoria estado, zerado numa requisição nova): anel F32
        [B][10240][8], registros de k [B][16][CAP][128], checkpoint [B][48][4][128][32], erro [B][48][4][CAP][32],
        decaimento [B][48][4][CAP]; controle I32 [B][4] = {ini, w, modo, p} escrito pelo host antes do passo.
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    B, T, M, CAP, C, HK, HV, V = p['B'], p['T'], p['M'], p['CAP'], p['C'], p['HK'], p['HV'], p['DV']
    H, DK = GDN['HIDDEN'], p['DK']
    if (p.get('update') != UPDATE_REC_395 or mixed.forma != (M, H) or saida.forma != (M, H)
            or mixed.dtype != 'bf16' or saida.dtype not in ('bf16', 'f32') or saida.categoria in ('peso', 'entrada')):
        raise ValueError('GDN gfx1151 exige plano da §9.gdnrec, mixed M x 2560 BF16 e saída M x 2560 BF16 ou F32')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    w_in = b('in_proj_qkvzba.weight', (QZBA, H), 'fp8', 'peso')
    s_in = b('in_proj_qkvzba.weight_scale', (QZBA,), 'f32', 'peso')
    w_conv = b('conv1d.weight', (C * 4,), 'f32', 'peso')
    a_log = b('A_log', (HV,), 'f32', 'peso')
    dt_bias = b('dt_bias', (HV,), 'f32', 'peso')
    w_norm = b('norm.weight', (V,), 'f32', 'peso')
    w_out = b('out_proj.weight', (H, HV * V), 'fp8', 'peso')
    s_out = b('out_proj.weight_scale', (H,), 'f32', 'peso')
    controle = b('rec.controle', (B, 4), 'i32', 'entrada')
    anel = b('rec.anel', (B, C, 8), 'f32', 'estado')
    reg_k = b('rec.registros_k', (B, HK, CAP, p['DK']), 'f32', 'estado')
    ckpt = b('rec.checkpoint', (B, HV, 4, p['DK'], 32), 'f32', 'estado')
    erro = b('rec.erro', (B, HV, 4, CAP, 32), 'f32', 'estado')
    decai = b('rec.decaimento', (B, HV, 4, CAP), 'f32', 'estado')
    qkvz = b('qkvzba', (M, QZBA), 'f32')
    qk = b('rec.qk', (B, HK, T, 2 * DK), 'f32')
    parcial = b('rec.parcial', (B, HV, 4, T, 33), 'f32')
    normed = b('norm.saida', (M, HV * V), 'bf16')
    t0 = len(c.tarefas)
    _gemm_w8a16_395(c, prefixo + '.in_proj_qkvzba', mixed, w_in, s_in, qkvz, m=M, n=QZBA, k=H)
    linhas = lambda r: A(qkvz.id, Modo.LER, r * T * QZBA, T * QZBA)
    base = {'M': M, 'TAMANHO': T, 'PARTES': B, 'ENTRADA_ISOLADA': ENTRADA_REC_395}
    for r in range(B):
        for kh in range(HK):
            c.tarefa('%s.rec.conv.r%d.k%d' % (prefixo, r, kh), Opcode.CONVOLUCAO, requisicao=r, cabeca=kh,
                     acessos=(linhas(r), A(w_conv.id, Modo.LER, 0, C * 4), A(controle.id, Modo.LER, r * 4, 4),
                              A(anel.id, Modo.LER_GRAVAR, (r * C + kh * DK) * 8, DK * 8),
                              A(anel.id, Modo.LER_GRAVAR, (r * C + HK * DK + kh * DK) * 8, DK * 8),
                              A(reg_k.id, Modo.LER_GRAVAR, (r * HK + kh) * CAP * DK, CAP * DK),
                              A(qk.id, Modo.GRAVAR, (r * HK + kh) * T * (2 * DK), T * (2 * DK))),
                     parametros={**base, 'CONTEXTO': CAP, 'CORPO': CORPO_CONV_GDN_POOL})
    for r in range(B):
        for h in range(HV):
            rk = r * HK + h // (HV // HK)
            for g in range(4):
                rg = (r * HV + h) * 4 + g
                c.tarefa('%s.rec.colunas.r%d.h%d.g%d' % (prefixo, r, h, g), Opcode.GDN_ATUALIZAR, requisicao=r,
                         cabeca=h, inicio=32 * g, quantidade=32,
                         acessos=(linhas(r), A(w_conv.id, Modo.LER, 0, C * 4), A(a_log.id, Modo.LER, 0, HV),
                                  A(dt_bias.id, Modo.LER, 0, HV), A(controle.id, Modo.LER, r * 4, 4),
                                  A(anel.id, Modo.LER_GRAVAR, (r * C + 2 * HK * DK + h * DK + 32 * g) * 8, 256),
                                  A(qk.id, Modo.LER, rk * T * (2 * DK), T * (2 * DK)),
                                  A(reg_k.id, Modo.LER, rk * CAP * DK, CAP * DK),
                                  A(ckpt.id, Modo.LER_GRAVAR, rg * (DK * 32), DK * 32),
                                  A(erro.id, Modo.LER_GRAVAR, rg * CAP * 32, CAP * 32),
                                  A(decai.id, Modo.LER_GRAVAR, rg * CAP, CAP),
                                  A(parcial.id, Modo.GRAVAR, rg * T * 33, T * 33)),
                         parametros={**base, 'CONTEXTO': CAP, 'HEADS_V': HV, 'CORPO': CORPO_GDN_ATUALIZAR})
    for r in range(B):
        for h in range(HV):
            c.tarefa('%s.rec.porta.r%d.h%d' % (prefixo, r, h), Opcode.GDN_GATE, requisicao=r, cabeca=h,
                     quantidade=V,
                     acessos=(A(parcial.id, Modo.LER, (r * HV + h) * 4 * T * 33, 4 * T * 33), linhas(r),
                              A(w_norm.id, Modo.LER, 0, V))
                     + tuple(A(normed.id, Modo.GRAVAR, (r * T + t) * HV * V + h * V, V) for t in range(T)),
                     parametros={**base, 'EPS_BITS': EPS_BITS, 'CORPO': CORPO_GDN_GATE_BF16})
    _gemm_w8a16_395(c, prefixo + '.out_proj', normed, w_out, s_out, saida, m=M, n=H, k=HV * V)
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'estados': [anel.id, reg_k.id, ckpt.id, erro.id, decai.id]}


def emitir_camada_gdn(c, prefixo, mixed, saida, p):
    """Emite uma camada GDN de decode no construtor do caller; devolve ids/buffers.

    @param c: construtor do grafo
    @param prefixo: alias da camada
    @param mixed: entrada BF16 [M][2560]
    @param saida: saída BF16 [M][2560]
    @param p: plano de plano_gdn_u3
    @return: dict com prefixo, faixa de tarefas, saída e estados
    @llmdoc O plano escolhe o emissor: FLA do gfx950, recorrência ReplaySSM exata do gfx1151 (§9.gdnrec) ou o DAG
        ReplaySSM do gfx942.
    """
    if p.get('update') == 'FLA_CDNA4':
        return _emitir_camada_gdn_cdna4(c, prefixo, mixed, saida, p)
    if p.get('update') == UPDATE_REC_395:
        return _emitir_camada_gdn_rec_395(c, prefixo, mixed, saida, p)
    from grafo.descritores import Acesso, Modo, Opcode
    B, T, M, cap, bh, S, L = p['B'], p['T'], p['M'], p['CAP'], p['BH'], p['slots'], p['L']
    C, Q, QZ, HV, V = p['C'], p['C'], p['QKVZ'], p['HV'], p['DV']
    HD = HV * V
    if (mixed.forma != (M, 2560) or saida.forma != (M, 2560) or mixed.dtype != 'bf16' or saida.dtype != 'bf16'
            or saida.categoria in ('peso', 'entrada')):
        raise ValueError('Fronteira GDN U3 exige mixed/saída M x 2560 BF16')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    QZ = QZBA  # stride de linha do buffer qkvzba (qkv|z|b|a), como o split do Original
    w_qkvzba = b('in_proj_qkvzba.weight', (QZBA, 2560), 'bf16', 'peso')
    w_conv = b('conv1d.weight', (C, 4), 'bf16', 'peso')
    a_log = b('A_log', (HV,), 'bf16', 'peso')
    dt_bias = b('dt_bias', (HV,), 'bf16', 'peso')
    w_norm = b('norm.weight', (V,), 'bf16', 'peso')
    w_out = b('out_proj.weight', (2560, 6144), 'bf16', 'peso')
    pool = b('conv_state', (S, C, L), 'bf16', 'estado')
    ckpt = b('replayssm.ckpt', (S, HV, 128, V), p['ckpt_dtype'], 'estado')
    buf_k = b('replayssm.buf_k', (S, HV, cap, 128), 'bf16', 'estado')
    buf_u = b('replayssm.buf_u', (S, HV, cap, V), 'bf16', 'estado')
    buf_g = b('replayssm.buf_g', (S, HV, cap), 'f32', 'estado')
    write_pos = b('replayssm.write_pos', (S,), 'i32', 'entrada')
    slot_idx = b('replayssm.slot_idx', (B,), 'i32', 'entrada')
    cu = b('cu_seqlens', (B + 1,), 'i32', 'entrada')
    conv_in = b('conv.slot_in', (B,), 'i32', 'entrada')
    conv_out_slot = b('conv.slot_out', (B,), 'i32', 'entrada')
    aceites = b('conv.num_accepted', (B,), 'i32', 'entrada')
    qkvz = b('qkvzba', (M, QZBA), 'bf16')
    BA0 = p['QKVZ']  # [b | a] nas colunas 16384..16479 de qkvzba
    conv_y = b('conv.saida', (M, C), 'bf16')
    prep, gb = b('prepared.qkv', (M, Q), 'f32'), b('prepared.gb', (M, 96), 'f32')
    k_hi, k_lo = b('reconstruir.k_hi', (B, HV, 128, bh), 'bf16'), b('reconstruir.k_lo', (B, HV, 128, bh), 'bf16')
    u_t, decay = b('reconstruir.u_t', (B, HV, 128, bh), 'bf16'), b('reconstruir.decay', (B, HV), 'f32')
    inicial = b('reconstruir.inicial', (B, HV, 128, V), 'f32')
    morto = estado_morto(p)
    estado = None if morto else b('recorrencia.estado', (B, HV, 128, V), 'f32')
    y, u = b('recorrencia.y', (M, HV, V), 'f32'), b('recorrencia.u', (M, HV, V), 'f32')
    core = b('core_attn_out', (M, HV, V), 'bf16')
    normed = b('norm.saida', (M, 6144), 'bf16')
    t0 = len(c.tarefas)
    ordem = p.get('densa_ordem_hipblaslt', False)
    A = Acesso
    r73 = p.get('conv_estado_paralelo', False)
    g1 = p.get('conv_prep_fundido', False)
    p4 = p4_conv_epilogo_plano(p)
    if p4:
        # P4-EPILOGO: as 128 tarefas larga das colunas Q/K (0..4095) fazem a conv dos seus 32 canais para todos os
        # requests (pool na faixa virtual de cada request; controles inteiros para a guarda G1 de cada request).
        def epilogo_conv(col):
            if col >= 4096:
                return None
            return ((A(w_conv.id, Modo.LER, 0, C * 4),)
                    + tuple(A(pool.id, Modo.LER_GRAVAR, (r * C + col) * L, 32 * L) for r in range(B))
                    + tuple(A(conv_y.id, Modo.GRAVAR, row * C + col, 32) for row in range(M))
                    + (A(conv_in.id, Modo.LER, 0, B), A(conv_out_slot.id, Modo.LER, 0, B),
                       A(aceites.id, Modo.LER, 0, B), A(cu.id, Modo.LER, 0, B + 1)),
                    {'KERNEL': 4, 'DILATACAO': 1, 'CANAIS': C, 'TAMANHO': L, 'CONTEXTO': T, 'LOTE_BUFFER': S,
                     'GRUPOS': p['layout'], 'PARTES': B})
    else:
        epilogo_conv = None
    # PROF-GDN (--cadeia-gdn-z-tardio, com as fatias): os tiles de z (colunas 10240..16383, lidos só pelos gates)
    # dependem do tile i de qkv: o in_proj do caminho crítico (qkv|b|a -> conv) não divide a banda com eles.
    _gemm_densa(c, prefixo + '.in_proj_qkvzba', mixed, w_qkvzba, qkvz, m=M, n=QZBA, k=2560, ordem_hipblaslt=ordem,
                tardias=(C, BA0) if fatias(p) and _Z_TARDIO.get() else None, epilogo_conv=epilogo_conv)
    ctl = lambda r: (A(conv_in.id, Modo.LER, 0, B), A(conv_out_slot.id, Modo.LER, 0, B),  # noqa: E731
                     A(aceites.id, Modo.LER, r, 1), A(cu.id, Modo.LER, 0, B + 1))
    gp = {'KERNEL': 4, 'DILATACAO': 1, 'CANAIS': C, 'TAMANHO': L, 'CONTEXTO': T, 'DIM': QZ, 'LOTE_BUFFER': S,
          'GRUPOS': p['layout'], 'PARTES': B, 'CORPO': CORPO_CONV_GDN_POOL}
    for r in range(B if g1 else 0):
        # G1: conv + GDN_PREPARAR por cabeça. QK: cabeça K kh (Q kh e K kh, wave 0/1); V: par de cabeças vp
        # (V 2vp, 2vp+1) e gates g/beta dessas cabeças. Faixas virtuais R73 do pool por request.
        rows = range(r * T, r * T + T)
        for kh in range(16 if p4 else 0):
            # P4-EPILOGO: só a norma L2 da cabeça K kh (Q e K) sobre conv.saida gravada pelo epílogo do in_proj.
            q0, k0 = kh * 128, 2048 + kh * 128
            c.tarefa('%s.conv.req%d.qk%d' % (prefixo, r, kh), Opcode.CONVOLUCAO, requisicao=r, cabeca=kh, inicio=q0,
                     quantidade=128,
                     acessos=tuple(A(conv_y.id, Modo.LER, row * C + q0, 128) for row in rows)
                     + tuple(A(conv_y.id, Modo.LER, row * C + k0, 128) for row in rows)
                     + tuple(A(prep.id, Modo.GRAVAR, row * Q + q0, 128) for row in rows)
                     + tuple(A(prep.id, Modo.GRAVAR, row * Q + k0, 128) for row in rows),
                     parametros={'CANAIS': C, 'CONTEXTO': T, 'PARTES': B, 'ENTRADA_ISOLADA': 4,
                                 'CORPO': CORPO_CONV_GDN_POOL})
        for kh in range(0 if p4 else 16):
            q0, k0 = kh * 128, 2048 + kh * 128
            c.tarefa('%s.conv.req%d.qk%d' % (prefixo, r, kh), Opcode.CONVOLUCAO, requisicao=r, cabeca=kh, inicio=q0,
                     quantidade=128,
                     acessos=tuple(A(qkvz.id, Modo.LER, row * QZ + q0, 128) for row in rows)
                     + tuple(A(qkvz.id, Modo.LER, row * QZ + k0, 128) for row in rows)
                     + (A(w_conv.id, Modo.LER, 0, C * 4), A(pool.id, Modo.LER_GRAVAR, (r * C + q0) * L, 128 * L),
                        A(pool.id, Modo.LER_GRAVAR, (r * C + k0) * L, 128 * L))
                     + tuple(A(conv_y.id, Modo.GRAVAR, row * C + q0, 128) for row in rows)
                     + tuple(A(conv_y.id, Modo.GRAVAR, row * C + k0, 128) for row in rows)
                     + tuple(A(prep.id, Modo.GRAVAR, row * Q + q0, 128) for row in rows)
                     + tuple(A(prep.id, Modo.GRAVAR, row * Q + k0, 128) for row in rows) + ctl(r),
                     parametros=dict(gp, ENTRADA_ISOLADA=2))
        for vp in range(24):
            c0 = 4096 + vp * 256
            c.tarefa('%s.conv.req%d.v%d' % (prefixo, r, vp), Opcode.CONVOLUCAO, requisicao=r, cabeca=vp, inicio=c0,
                     quantidade=256,
                     acessos=tuple(A(qkvz.id, Modo.LER, row * QZ + c0, 256) for row in rows)
                     + (A(w_conv.id, Modo.LER, 0, C * 4), A(pool.id, Modo.LER_GRAVAR, (r * C + c0) * L, 256 * L))
                     + tuple(A(conv_y.id, Modo.GRAVAR, row * C + c0, 256) for row in rows)
                     + tuple(A(prep.id, Modo.GRAVAR, row * Q + c0, 256) for row in rows)
                     + tuple(A(gb.id, Modo.GRAVAR, row * 96 + 2 * vp, 2) for row in rows)
                     + tuple(A(gb.id, Modo.GRAVAR, row * 96 + HV + 2 * vp, 2) for row in rows)
                     + tuple(A(qkvz.id, Modo.LER, row * QZ + BA0 + HV + 2 * vp, 2) for row in rows)
                     + tuple(A(qkvz.id, Modo.LER, row * QZ + BA0 + 2 * vp, 2) for row in rows)
                     + (A(a_log.id, Modo.LER, 0, HV), A(dt_bias.id, Modo.LER, 0, HV)) + ctl(r),
                     parametros=dict(gp, ENTRADA_ISOLADA=3))
    for r in range(B if r73 and not g1 else 0):
        # R73: faixa de canais por tarefa (x só das colunas da faixa: depende só dos tiles GEMM delas);
        # pool na faixa VIRTUAL do request (r*C+c0)*L, disjunta entre requests; controles de todos os
        # requests para a guarda de slots distintos no device.
        nb = p['conv_bloco']
        for c0 in range(0, C, nb):
            c.tarefa('%s.conv.req%d.c%d' % (prefixo, r, c0), Opcode.CONVOLUCAO, requisicao=r, inicio=c0, quantidade=nb,
                     acessos=tuple(A(qkvz.id, Modo.LER, (r * T + j) * QZ + c0, nb) for j in range(T))
                     + (A(w_conv.id, Modo.LER, 0, C * 4), A(pool.id, Modo.LER_GRAVAR, (r * C + c0) * L, nb * L))
                     + tuple(A(conv_y.id, Modo.GRAVAR, (r * T + j) * C + c0, nb) for j in range(T))
                     + (A(conv_in.id, Modo.LER, 0, B), A(conv_out_slot.id, Modo.LER, 0, B),
                        A(aceites.id, Modo.LER, r, 1), A(cu.id, Modo.LER, 0, B + 1)),
                     parametros={'KERNEL': 4, 'DILATACAO': 1, 'CANAIS': C, 'TAMANHO': L, 'CONTEXTO': T,
                                 'DIM': QZ, 'LOTE_BUFFER': S, 'GRUPOS': p['layout'], 'PARTES': B,
                                 'ENTRADA_ISOLADA': 1, 'CORPO': CORPO_CONV_GDN_POOL})
    for r in range(0 if r73 else B):
        c.tarefa('%s.conv.req%d' % (prefixo, r), Opcode.CONVOLUCAO, requisicao=r, quantidade=C,
                 acessos=(A(qkvz.id, Modo.LER, r * T * QZ, (T - 1) * QZ + C), A(w_conv.id, Modo.LER, 0, C * 4),
                          A(pool.id, Modo.LER_GRAVAR, 0, S * C * L), A(conv_y.id, Modo.GRAVAR, r * T * C, T * C),
                          A(conv_in.id, Modo.LER, r, 1), A(conv_out_slot.id, Modo.LER, r, 1),
                          A(aceites.id, Modo.LER, r, 1), A(cu.id, Modo.LER, r, 2)),
                 parametros={'KERNEL': 4, 'DILATACAO': 1, 'CANAIS': C, 'TAMANHO': L, 'CONTEXTO': T,
                             'DIM': QZ, 'LOTE_BUFFER': S, 'GRUPOS': p['layout'], 'CORPO': CORPO_CONV_GDN_POOL})
    for row in range(0 if g1 else M):
        c.tarefa('%s.prepare.r%d' % (prefixo, row), Opcode.GDN_PREPARAR, requisicao=row // T,
                 acessos=(A(conv_y.id, Modo.LER, row * C, C), A(qkvz.id, Modo.LER, row * QZ + BA0 + HV, HV),
                          A(qkvz.id, Modo.LER, row * QZ + BA0, HV), A(a_log.id, Modo.LER, 0, HV),
                          A(dt_bias.id, Modo.LER, 0, HV), A(prep.id, Modo.GRAVAR, row * Q, Q),
                          A(gb.id, Modo.GRAVAR, row * 96, 96)),
                 parametros={'HEADS_K': 16, 'HEADS_V': HV, 'DIM_K': 128, 'DIM_V': V, 'TAMANHO': T,
                             'CORPO': CORPO_GDN_PREPARAR})  # T1: l2norm T1 tiled (recíproco + MUL)
    rp = {'CONTEXTO': cap, 'GRUPOS': bh, 'LOTE_BUFFER': S, 'TAMANHO': T, 'CORPO': CORPO_GDN_RECONSTRUIR}
    for r in range(B):
        for h in range(HV):
            off, so = (r * HV + h) * 128 * bh, (r * HV + h) * 128 * V
            nome = '%s.reconstruir.req%d.h%d' % (prefixo, r, h)
            c.tarefa(nome + '.f0', Opcode.GDN_RECONSTRUIR, requisicao=r, cabeca=h, quantidade=128 * bh,
                     acessos=(A(buf_k.id, Modo.LER, 0, buf_k.elementos), A(buf_u.id, Modo.LER, 0, buf_u.elementos),
                              A(buf_g.id, Modo.LER, 0, buf_g.elementos), A(write_pos.id, Modo.LER, 0, S),
                              A(slot_idx.id, Modo.LER, r, 1), A(k_hi.id, Modo.GRAVAR, off, 128 * bh),
                              A(k_lo.id, Modo.GRAVAR, off, 128 * bh), A(u_t.id, Modo.GRAVAR, off, 128 * bh),
                              A(decay.id, Modo.GRAVAR, r * HV + h, 1)),
                     parametros=dict(rp, ENTRADA_ISOLADA=0))
            for row in range(0, 128, 16):
                c.tarefa(nome + '.f1.%d' % row, Opcode.GDN_RECONSTRUIR, requisicao=r, cabeca=h, inicio=row,
                         quantidade=2048,
                         acessos=(A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, r, 1),
                                  A(k_hi.id, Modo.LER, off, 128 * bh), A(k_lo.id, Modo.LER, off, 128 * bh),
                                  A(u_t.id, Modo.LER, off, 128 * bh), A(inicial.id, Modo.GRAVAR, so + row * V, 2048)),
                         parametros=dict(rp, ENTRADA_ISOLADA=1))
            c.tarefa(nome + '.f2', Opcode.GDN_RECONSTRUIR, requisicao=r, cabeca=h, quantidade=128 * V,
                     acessos=(A(ckpt.id, Modo.LER, 0, ckpt.elementos), A(write_pos.id, Modo.LER, 0, S),
                              A(slot_idx.id, Modo.LER, r, 1), A(decay.id, Modo.LER, r * HV + h, 1),
                              A(inicial.id, Modo.LER_GRAVAR, so, 128 * V)),
                     parametros=dict(rp, ENTRADA_ISOLADA=2))
            if morto:
                continue  # ESTADO-MORTO: a FATIA lê `inicial` direto; sem cópia
            c.tarefa('%s.estado.req%d.h%d' % (prefixo, r, h), Opcode.COPIAR, requisicao=r, cabeca=h,
                     quantidade=128 * V, acessos=(A(inicial.id, Modo.LER, so, 128 * V),
                                                  A(estado.id, Modo.GRAVAR, so, 128 * V)),
                     parametros={'CORPO': CORPO_COPIAR_ESTADO_GDN})
    g2 = p.get('gdn_g2', False)
    if fatias(p):
        # PROF-GDN: 4 FATIAS por (r, h) (grupo g = colunas V 32g..32g+31; estado na faixa VIRTUAL head+4096g, que
        # particiona o head como as colunas reais) e o GATE do (r, h) depois delas (lê y das 4 fatias).
        for r in range(B):
            for h in range(HV):
                cab = (r * HV + h) * 128 * V
                kh = h // (HV // 16)
                for g in range(4):
                    # Só as faixas de prep/gb do head (q/k da cabeça K kh, v das 32 colunas, g e beta): a fatia
                    # depende das duas tarefas conv do head (G1: qk kh e v h//2), não das 40 do request.
                    # ESTADO-MORTO: S lido de `inicial` (só LER, mesma faixa virtual do grupo), sem gravação.
                    acc = ((A(inicial.id, Modo.LER, cab + g * 4096, 4096) if morto
                            else A(estado.id, Modo.LER_GRAVAR, cab + g * 4096, 4096),)
                           + tuple(A(y.id, Modo.GRAVAR, ((r * T + t) * HV + h) * V + 32 * g, 32) for t in range(T))
                           + tuple(A(u.id, Modo.GRAVAR, ((r * T + t) * HV + h) * V + 32 * g, 32) for t in range(T))
                           + sum(((A(prep.id, Modo.LER, (r * T + t) * Q + kh * 128, 128),
                                   A(prep.id, Modo.LER, (r * T + t) * Q + 2048 + kh * 128, 128),
                                   A(prep.id, Modo.LER, (r * T + t) * Q + 4096 + h * V + 32 * g, 32),
                                   A(gb.id, Modo.LER, (r * T + t) * 96 + h, 1),
                                   A(gb.id, Modo.LER, (r * T + t) * 96 + HV + h, 1)) for t in range(T)), ()))
                    c.tarefa('%s.update.r%d.h%d.g%d' % (prefixo, r * T, h, g), Opcode.GDN_ATUALIZAR, requisicao=r,
                             cabeca=h, inicio=32 * g, quantidade=32, acessos=acc,
                             parametros={'DIM_K': 128, 'DIM_V': V, 'TAMANHO': T, 'PARTES': T, 'ENTRADA_ISOLADA': 3,
                                         'CORPO': CORPO_GDN_ATUALIZAR})
                rows = range(r * T, r * T + T)
                c.tarefa('%s.gate.r%d.h%d' % (prefixo, r * T, h), Opcode.GDN_GATE, requisicao=r, cabeca=h,
                         quantidade=V,
                         acessos=(tuple(A(y.id, Modo.LER, (row * HV + h) * V, V) for row in rows)
                                  + tuple(A(core.id, Modo.GRAVAR, (row * HV + h) * V, V) for row in rows)
                                  + tuple(A(qkvz.id, Modo.LER, row * QZ + C + h * V, V) for row in rows)
                                  + (A(w_norm.id, Modo.LER, 0, V),)
                                  + tuple(A(normed.id, Modo.GRAVAR, row * HD + h * V, V) for row in rows)
                                  + (A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, r, 1),
                                     A(cu.id, Modo.LER, r, 2))),
                         parametros={'ENTRADA_ISOLADA': 2, 'TAMANHO': T, 'CONTEXTO': cap, 'LOTE_BUFFER': S,
                                     'EPS_BITS': EPS_BITS, 'CORPO': CORPO_GDN_GATE_BF16})
    elif p.get('atualizar_t4_fundido'):
        # R67: uma tarefa por (request, head) com os T=4 tokens em sequência (mesma ordem por elemento das 4
        # tarefas encadeadas pelo estado): prep/gb das T linhas do request (faixa contígua), estado LER_GRAVAR,
        # y e u de cada token. O COPIAR inicial->estado e a PUBLICAR seguem iguais.
        for r in range(B):
            for h in range(HV):
                acc = ((A(prep.id, Modo.LER, r * T * Q, T * Q), A(gb.id, Modo.LER, r * T * 96, T * 96),
                        A(estado.id, Modo.LER_GRAVAR, (r * HV + h) * 128 * V, 128 * V))
                       + tuple(A(y.id, Modo.GRAVAR, ((r * T + t) * HV + h) * V, V) for t in range(T))
                       + tuple(A(u.id, Modo.GRAVAR, ((r * T + t) * HV + h) * V, V) for t in range(T)))
                pars = {'DIM_K': 128, 'DIM_V': V, 'TAMANHO': T, 'PARTES': T, 'CORPO': CORPO_GDN_ATUALIZAR}
                if g2:
                    # G2: core BF16 (máscara do publisher), z/peso da norma e norm.saida do head nos 4 tokens;
                    # controles do request para a máscara (write_pos inteiro: slot indireto).
                    rows = range(r * T, r * T + T)
                    acc += (tuple(A(core.id, Modo.GRAVAR, (row * HV + h) * V, V) for row in rows)
                            + tuple(A(qkvz.id, Modo.LER, row * QZ + C + h * V, V) for row in rows)
                            + (A(w_norm.id, Modo.LER, 0, V),)
                            + tuple(A(normed.id, Modo.GRAVAR, row * HD + h * V, V) for row in rows)
                            + (A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, r, 1),
                               A(cu.id, Modo.LER, r, 2)))
                    pars.update(ENTRADA_ISOLADA=2, CONTEXTO=cap, LOTE_BUFFER=S, EPS_BITS=EPS_BITS)
                c.tarefa('%s.update.r%d.h%d' % (prefixo, r * T, h), Opcode.GDN_ATUALIZAR, requisicao=r, cabeca=h,
                         acessos=acc, parametros=pars)
    for row in (() if p.get('atualizar_t4_fundido') else range(M)):
        r = row // T
        for h in range(HV):
            kh = h // (HV // 16)
            acc = (A(prep.id, Modo.LER, row * Q + kh * 128, 128),
                   A(prep.id, Modo.LER, row * Q + 2048 + kh * 128, 128),
                   A(prep.id, Modo.LER, row * Q + 4096 + h * V, V), A(gb.id, Modo.LER, row * 96 + h, 1),
                   A(gb.id, Modo.LER, row * 96 + HV + h, 1),
                   A(estado.id, Modo.LER_GRAVAR, (r * HV + h) * 128 * V, 128 * V),
                   A(y.id, Modo.GRAVAR, (row * HV + h) * V, V), A(u.id, Modo.GRAVAR, (row * HV + h) * V, V))
            pars = {'DIM_K': 128, 'DIM_V': V, 'CORPO': CORPO_GDN_ATUALIZAR}
            if T == 1:
                # T1 tiled records (forma: 15 acessos): y vem de checkpoint + records do
                # slot vivo, como o ReplaySSM T1_TILED do Original; S_h é diagnóstico.
                acc += (A(ckpt.id, Modo.LER, 0, ckpt.elementos), A(buf_k.id, Modo.LER, 0, buf_k.elementos),
                        A(buf_u.id, Modo.LER, 0, buf_u.elementos), A(buf_g.id, Modo.LER, 0, buf_g.elementos),
                        A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, r, 1), A(cu.id, Modo.LER, r, 2))
                pars.update(CONTEXTO=cap, TAMANHO=1, LOTE_BUFFER=S)
            else:
                pars['TAMANHO'] = 4  # MACDECAY T4 explícito; admissão recusa este corpo em T1
            c.tarefa('%s.update.r%d.h%d' % (prefixo, row, h), Opcode.GDN_ATUALIZAR, requisicao=r, cabeca=h,
                     acessos=acc, parametros=pars)
    for r in range(B if g2 else 0):
        # G2: publisher R73 só de estado (records/checkpoint), sem y/core; ramo predecessor só de FIM.
        for h in range(HV):
            rh = r * HV + h
            c.tarefa('%s.publicar.req%d.h%d' % (prefixo, r, h), Opcode.PUBLICAR_ESTADO, requisicao=r, cabeca=h,
                     acessos=(A(prep.id, Modo.LER, r * T * Q, T * Q), A(gb.id, Modo.LER, r * T * 96, T * 96))
                     + tuple(A(u.id, Modo.LER, ((r * T + j) * HV + h) * V, V) for j in range(T))
                     + (A(inicial.id, Modo.LER, rh * 128 * V, 128 * V),
                        A(ckpt.id, Modo.LER_GRAVAR, rh * 128 * V, 128 * V),
                        A(buf_k.id, Modo.LER_GRAVAR, rh * cap * 128, cap * 128),
                        A(buf_u.id, Modo.LER_GRAVAR, rh * cap * V, cap * V),
                        A(buf_g.id, Modo.LER_GRAVAR, rh * cap, cap),
                        A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, 0, B), A(cu.id, Modo.LER, 0, B + 1)),
                     parametros={'M': T, 'TAMANHO': T, 'CONTEXTO': cap, 'LOTE_BUFFER': S, 'PARTES': B,
                                 'ENTRADA_ISOLADA': 2, 'CORPO': CORPO_PUBLICAR_GDN})
    for r in range(B if r73 and not g2 else 0):
        # R73: publisher por (request, head); pools nas faixas VIRTUAIS do (r,h) (disjuntas entre requests),
        # u/y/saída só do head (o GATE do head depende só deste publisher).
        for h in range(HV):
            rh = r * HV + h
            c.tarefa('%s.publicar.req%d.h%d' % (prefixo, r, h), Opcode.PUBLICAR_ESTADO, requisicao=r, cabeca=h,
                     acessos=(A(prep.id, Modo.LER, r * T * Q, T * Q), A(gb.id, Modo.LER, r * T * 96, T * 96))
                     + tuple(A(u.id, Modo.LER, ((r * T + j) * HV + h) * V, V) for j in range(T))
                     + (A(inicial.id, Modo.LER, rh * 128 * V, 128 * V),)
                     + tuple(A(y.id, Modo.LER, ((r * T + j) * HV + h) * V, V) for j in range(T))
                     + tuple(A(core.id, Modo.GRAVAR, ((r * T + j) * HV + h) * V, V) for j in range(T))
                     + (A(ckpt.id, Modo.LER_GRAVAR, rh * 128 * V, 128 * V),
                        A(buf_k.id, Modo.LER_GRAVAR, rh * cap * 128, cap * 128),
                        A(buf_u.id, Modo.LER_GRAVAR, rh * cap * V, cap * V),
                        A(buf_g.id, Modo.LER_GRAVAR, rh * cap, cap),
                        A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, 0, B), A(cu.id, Modo.LER, 0, B + 1)),
                     parametros={'M': T, 'TAMANHO': T, 'CONTEXTO': cap, 'LOTE_BUFFER': S, 'PARTES': B,
                                 'ENTRADA_ISOLADA': 1, 'CORPO': CORPO_PUBLICAR_GDN})
    for r in range(0 if r73 else B):
        c.tarefa('%s.publicar.req%d' % (prefixo, r), Opcode.PUBLICAR_ESTADO, requisicao=r,
                 acessos=(A(prep.id, Modo.LER, r * T * Q, T * Q), A(gb.id, Modo.LER, r * T * 96, T * 96),
                          A(u.id, Modo.LER, r * T * HD, T * HD), A(inicial.id, Modo.LER, r * HV * 128 * V, HV * 128 * V),
                          A(y.id, Modo.LER, r * T * HD, T * HD), A(core.id, Modo.GRAVAR, r * T * HD, T * HD),
                          A(ckpt.id, Modo.LER_GRAVAR, 0, ckpt.elementos), A(buf_k.id, Modo.LER_GRAVAR, 0, buf_k.elementos),
                          A(buf_u.id, Modo.LER_GRAVAR, 0, buf_u.elementos), A(buf_g.id, Modo.LER_GRAVAR, 0, buf_g.elementos),
                          A(write_pos.id, Modo.LER, 0, S), A(slot_idx.id, Modo.LER, r, 1), A(cu.id, Modo.LER, r, 2)),
                 parametros={'M': T, 'TAMANHO': T, 'CONTEXTO': cap, 'LOTE_BUFFER': S, 'PARTES': B,
                             'CORPO': CORPO_PUBLICAR_GDN})
    for row in range(0 if g2 else M):
        for h in range(HV):
            c.tarefa('%s.norm.r%d.h%d' % (prefixo, row, h), Opcode.GDN_GATE, requisicao=row // T, cabeca=h,
                     quantidade=V,
                     acessos=(A(core.id, Modo.LER, row * HD + h * V, V), A(qkvz.id, Modo.LER, row * QZ + C + h * V, V),
                              A(w_norm.id, Modo.LER, 0, V), A(normed.id, Modo.GRAVAR, row * HD + h * V, V)),
                     parametros={'EPS_BITS': EPS_BITS, 'CORPO': CORPO_GDN_GATE_BF16})
    _gemm_densa(c, prefixo + '.out_proj', normed, w_out, saida, m=M, n=2560, k=6144, ordem_hipblaslt=ordem)
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'estados': [pool.id, ckpt.id, buf_k.id, buf_u.id, buf_g.id, inicial.id] + ([] if morto else [estado.id])}


# ---------------------------------------------------------------------------
# U3b-PLE: PLE da camada 1 dentro da lista (DecoderLayer ATOM: X'' = X + PLE(X),
# antes do HC attn da camada 1). Mesma sequência do caller PLE de produção
# (ple_atom_emprestada_mi300.py, plano R29 substituir): publisher ngram →
# hash → gather FP8 → key/value BF16 → norm_key/norm_query → gate → norm_conv →
# conv (janela do pool) → publisher conv → soma → soma externa.
ALIAS_PLE = 'model.layers.1.ple'
ALVO_PLE = 'model.layers.1.attn_hyper_connection'
EOS_PLE = 248044


def ple_key_ordem_fechada(m, n, k):
    """R46: formas do key_proj PLE com a ordem hipBLASLt Original fechada (espelha
    ple_key_ordem_fechada de operacoes.h): rastreadas M1-8 e M12..32 passo 4."""
    return (n, k) == (10240, 2560) and (1 <= m <= 8 or (m <= 32 and m % 4 == 0))


def plano_ple_u3(p, *, ple_spec=None, ple_caps=None, key_ordem_hipblaslt=False, engram_slots=None):
    """Plano PLE a partir do plano GDN (B requests x q=T tokens, slots compartilhados).
    R46: key_ordem_hipblaslt pede ENTRADA_ISOLADA=1 (ordem hipBLASLt Original) no key_proj.

    @param p: plano GDN (plano_gdn_u3)
    @param ple_spec: MTP (None = q == 4)
    @param ple_caps: (cap ngram, cap conv) dos pools
    @param key_ordem_hipblaslt: ordem hipBLASLt Original no key_proj
    @param engram_slots: S do nível quente do Engram (só gfx1151; None = ENGRAM_SLOTS_PADRAO no emissor a16)
    @return: dict do plano
    @throws ValueError: combinação fora do contrato
    """
    if type(key_ordem_hipblaslt) is not bool:
        raise ValueError('key_ordem_hipblaslt exige bool literal')
    if engram_slots is not None and (p.get('alvo') != 'gfx1151' or type(engram_slots) is not int):
        raise ValueError('engram_slots (nível quente do Engram) só no gfx1151, inteiro')
    B, q, M, S = p['B'], p['T'], p['M'], p['slots']
    spec = (q == 4) if ple_spec is None else ple_spec
    if p.get('alvo') == 'gfx1151' and q in (16, 32, 64):
        # @llmdoc Prefill a16: cada token avança a mesma janela de nove BF16, sem pool ampliado nem MTP.
        caps = (2, 9) if ple_caps is None else tuple(ple_caps)
        if type(spec) is not bool or spec or caps != (2, 9) or B != 1 or S != B:
            raise ValueError('PLE prefill a16 exige B1, um slot, sem MTP e histórico conv9 (caps 2/9)')
    elif p.get('alvo') == 'gfx1151' and q not in (1, 4):
        # PORTE-395, prefill em blocos de q tokens (até 64): pools ngram/conv com a janela de decode mais q - 1 linhas
        # (a mesma regra que dá 2/9 em q1 e 5/12 em q4), sem MTP. [E] o porte do PLE em bloco é da F3/F6.
        caps = (1 + q, 8 + q) if ple_caps is None else tuple(ple_caps)
        if spec or caps != (1 + q, 8 + q) or not 1 <= q <= 64 or not 1 <= B <= 8:
            raise ValueError('PLE em bloco do gfx1151 exige q <= 64, sem MTP, pools (1+q, 8+q)')
    else:
        caps = ((5, 12) if spec else (2, 9)) if ple_caps is None else tuple(ple_caps)
        if (type(spec) is not bool or caps not in ((2, 9), (5, 12)) or spec and caps != (5, 12)
                or q not in (1, 4) or not 1 <= B <= 8):
            raise ValueError('PLE U3 exige pools ngram2/conv9 (+MTP3: 5/12), MTP só com 5/12, B1-8 q1/q4')
    pacote = _PACOTE_PLE.get()  # PACOTE-PLE: conv em blocos de 640 e publicação por faixas (opt-in)
    return dict(B=B, q=q, M=M, slots=S, spec=spec, cap_ngram=caps[0], cap_conv=caps[1],
                canais=dimensao('HC_LARGURA'), hidden=dimensao('OCULTO'),
                bloco_conv=PLE_BLOCO_CONV_PACOTE if pacote else dimensao('OCULTO'),
                **({'key_ordem_hipblaslt': True} if key_ordem_hipblaslt else {}),
                **({'engram_slots': engram_slots} if engram_slots is not None else {}),
                **({'faixas_publicar': PLE_FAIXAS_PUBLICAR} if pacote else {}),
                # PLE-FUSAO (gfx950, plano por alvo): o gate grava também a publicação BF16 (sem gated.bf16) e a soma
                # grava saida e X'' (sem soma_externa); mesmos buffers, mesmas contas por elemento.
                **({'fusoes_cdna4': True} if p.get('alvo') == 'gfx950' else {}))


def tarefas_ple(pp):
    """Contagem estática do PLE da camada 1 (sem FIM)."""
    M, B, b16 = pp['M'], pp['B'], (pp['M'] + 15) // 16
    r = {'SNAPSHOT': 2, 'PUBLICAR': 1 + pp.get('faixas_publicar', 1), 'HASH': 1, 'GATHER': 1, 'BF16_embedding': M,
         'GEMM_key': 640 * b16, 'GEMM_value': 160 * b16, 'NORMA_key': 4 * M, 'NORMA_query': 4 * M,
         'GATE': M, 'BF16_gated': 0 if pp.get('fusoes_cdna4') else M, 'NORMA_conv': 4 * M,
         'CONV': B * (pp['canais'] // pp['bloco_conv']), 'SOMA': M, 'SOMA_externa': 0 if pp.get('fusoes_cdna4') else M}
    r['total'] = sum(r.values())
    return r


def _gemm_ple(c, nome, x, w, y, *, m, n, k, ordem_hipblaslt=False, escala=None):
    """Tiles do key_proj/value_proj do PLE da camada 1.

    R46: ordem_hipblaslt pede ENTRADA_ISOLADA=1 (ordem hipBLASLt Original) no key nas formas fechadas.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param x: embedding BF16 do gather [M][K]
    @param w: peso [N][K] (BF16; INT8 por canal em binding FP8 com `escala`)
    @param y: saída [M][N] (BF16; F32 na forma W8A16)
    @param m: linhas
    @param n: colunas da saída (10240 key, 2560 value)
    @param k: K (2560)
    @param ordem_hipblaslt: ordem hipBLASLt Original no key (só a forma BF16)
    @param escala: None = GEMM BF16 do PLE; escala F32 [N] = CORPO 4 W8A16 (3 + M acessos)
    @return: None
    @throws ValueError: forma W8A16 fora do contrato do CORPO 4 (M > 64, faixa fora de 16..256 em múltiplos de 16)
    @llmdoc PORTE-395: no alvo com recorte (gfx1151) o key [10240] e o value [2560], que dividem o nível, saem juntos em
        ondas x grid_programa faixas, na proporção das colunas (64 + 16 no grid 80); nos CDNA, tiles de 16. Com
        `escala` (A4.1 da STUBS §9.serve: key 10240 x 2560 e value 2560 x 2560 no CORPO 4 pelo caminho do in_proj,
        saída F32 pelo dtype do binding) cada faixa é uma tarefa com as M linhas, acessos x, peso (span da faixa),
        escala (span da faixa) e uma saída por linha, como a densa W8A16 da GDN.
    """
    from grafo.descritores import Acesso, Modo, Opcode
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte, tarefas_por_onda
    extra = {'ENTRADA_ISOLADA': 1} if ordem_hipblaslt and ple_key_ordem_fechada(m, n, k) else {}
    rc = recorte_do_alvo()
    if rc is not None:
        cfg = rc['ple_proj']
        irmas = PLE_COLUNAS_PROJ_NIVEL
        cota = max(1, tarefas_por_onda(grid_do_recorte(), cfg['ondas']) * n // irmas)
        faixas = faixas_recorte(n, cota, alinhamento=cfg['alinhamento'])
    else:
        faixas = [(col, 16) for col in range(0, n, 16)]
    if escala is not None:
        if m > 64 or extra or any(q % 16 or not 16 <= q <= 256 for _, q in faixas):
            raise ValueError('PLE W8A16 (CORPO 4) exige M <= 64 e faixas de 16..256 colunas em múltiplos de 16: ' + nome)
        for col, q in faixas:
            c.tarefa('%s.tile.%d' % (nome, col // 16), Opcode.GEMM, inicio=col, quantidade=q,
                     acessos=(Acesso(x.id, Modo.LER, 0, m * k), Acesso(w.id, Modo.LER, col * k, q * k),
                              Acesso(escala.id, Modo.LER, col, q))
                     + tuple(Acesso(y.id, Modo.GRAVAR, r * n + col, q) for r in range(m)),
                     parametros={'M': m, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_GDN_DENSA})
        return
    for bm in range((m + 15) // 16):
        for col, q in faixas:
            acc = (Acesso(x.id, Modo.LER, 0, m * k), Acesso(w.id, Modo.LER, 0, n * k)) + tuple(
                Acesso(y.id, Modo.GRAVAR, r * n + col, q) for r in range(bm * 16, min(m, bm * 16 + 16)))
            c.tarefa('%s.tile.%d.%d' % (nome, bm, col // 16), Opcode.GEMM, cabeca=bm, inicio=col, quantidade=q,
                     acessos=acc, parametros={'M': m, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_PLE_BF16, **extra})


# PORTE-395: colunas do key_proj (HC_LARGURA, 10240) + value_proj (OCULTO, 2560) do PLE, que ocupam o mesmo nível
# (recorte proporcional).
PLE_COLUNAS_PROJ_NIVEL = dimensao('HC_LARGURA') + dimensao('OCULTO')


def _norma_ple(c, nome, x, w, y, *, m, corpo):
    from grafo.decode import acessos_norma
    from grafo.descritores import Opcode
    eps = struct.unpack('<I', struct.pack('<f', 1e-6))[0]
    h = dimensao('OCULTO')
    for row in range(4 * m):
        c.tarefa('%s.%d' % (nome, row), Opcode.NORMA, quantidade=h,
                 acessos=acessos_norma(x, w, y, linha=row, grupos=4),
                 parametros={'GEMMA': 1, 'EPS_BITS': eps, 'CORPO': corpo})


# PLE no regime a16 do gfx1151 (STUBS §9.serve, A4.2/A4.3 da frente DEVICE-SERVE, operacoes_ple.h): histórico BF16 de
# 9 posições da conv (dilatação 3, kernel 4) e faixas de canais da conv por tarefa (as da prova_integ_ple).
PLE_A16_JANELA, PLE_A16_CANAIS_CONV = 9, 1024
# Nível quente do Engram (gather de 6 acessos da frente ENGRAM-SERVE): S linhas FP8 de 160 B na GPU. Padrão [E]:
# 10^8 slots = 16,0 GB (14,9 GiB), dentro dos 19,87 GiB livres na GPU depois da carga dos pesos (coordenação, 05/11),
# com o estado do programa M1 e uma margem; o gerador recebe outro S por `engram_slots` (CLI --engram-slots).
ENGRAM_LINHA_BYTES, ENGRAM_SLOTS_PADRAO = dimensao('ENGRAM_LARGURA'), 100_000_000


def _emitir_ple_camada1_a16(c, x, x2, pp, *, prefixo=ALIAS_PLE):
    """PLE da camada 1 a16 do gfx1151: decode q1/q4 ou prefill B1/T16,32,64, do token ao X''.

    @param c: construtor do grafo
    @param x: resíduo HC F32 [M][4·2560] (X)
    @param x2: X'' F32 [M][4·2560] (saída da PLE)
    @param pp: plano de plano_ple_u3 (q1/q4 ou prefill B1/q16,32,64; histórico de 9; `engram_slots` = S)
    @return: dict com ids e buffers do PLE
    @throws ValueError: plano fora do a16 ou S fora de [16·M, 2³¹)
    @llmdoc DAG (provado pelas frentes DEVICE-SERVE, prova_integ_ple camada1/4, e ENGRAM-SERVE, engram1/4):
        PLE_HASH caller (CORPO 15, ENTRADA_ISOLADA 1) sobre o token I64 e o contexto n-gram [B][2] I64 que o host
        escreve (`engram.contexto`: os dois tokens anteriores, EOS 248044 quando não há), com os inícios I32 [B+1]
        (`engram.inicios`) e as constantes I64 do checkpoint → gather Engram (PLE_GATHER CORPO 15, ENTRADA_ISOLADA 1,
        6 acessos: ids do hash, ids do host I64 [M·16], slots I32 [M·16], nível quente FP8 [S·160], escala F32 [1],
        emb BF16 [M][2560]) → key/value W8A16 F32 (A4.1) → norm_key e norm_query (NORMA CORPO 18 F32, peso BF16) →
        gate (PLE_GATE sem CORPO e sem ENTRADA_ISOLADA, HC 4, HIDDEN 2560) → norm_conv → conv (CONVOLUCAO sem CORPO,
        KERNEL 4, DILATACAO 3, faixas de PLE_A16_CANAIS_CONV canais, histórico BF16 [B][10240][9] no lugar) →
        PLE_RESIDUAL CORPO 16 (RNE_BF16(x + (gated + conv)) em F32). Todos os vínculos do Engram são `entrada`
        (readonly, escritos pelo host com a GPU parada, engram::preparar_passo); sem pool ngram e sem snapshot:
        o contexto n-gram é do host. q4 usa a conv sequencial TAMANHO=4 (2q+2 acessos), conserva histórico [B,C,9]
        mesmo quando o plano legado anuncia cap_conv=12. O verify-m4 só lê o histórico e publica o prefixo em
        publicar-m4. No prefill, inícios=[0,M], contexto I64[1,2], ids/slots [M,16]; a conv unitária percorre os
        tokens na ordem sobre a mesma faixa LER_GRAVAR do histórico, inferindo RAW/WAW entre tokens.
        As dependências saem dos spans; demais programas avançam q tokens.
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    B, M, S, q = pp['B'], pp['M'], pp['slots'], pp['q']
    C, H = pp['canais'], pp['hidden']
    ns = pp.get('engram_slots', ENGRAM_SLOTS_PADRAO)
    prefill = B == 1 and q in (16, 32, 64) and M == q and pp['spec'] is False
    if ((q not in (1, 4) and not prefill) or S != B
            or pp['cap_conv'] not in ((9, 12) if q == 4 else (PLE_A16_JANELA,))
            or type(ns) is not int or not 16 * M <= ns < 2 ** 31):
        raise ValueError('PLE a16 exige q1/q4 ou prefill B1/T16,32,64, um slot por requisição '
                         'e 16·M <= S < 2^31 (S=%r)' % ns)
    if x.forma != (M, C) or x2.forma != (M, C) or x.dtype != 'f32' or x2.dtype != 'f32':
        raise ValueError('PLE a16 exige X/X\'\' F32 M x 10240')
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    ids_in = b('input_ids', (M,), 'i64', 'entrada')
    ctx = b('engram.contexto', (B, 2), 'i64', 'entrada')
    starts = b('engram.inicios', (B + 1,), 'i32', 'entrada')
    mult = b('layer_multipliers', (3,), 'i64', 'peso')
    sizes, offs = b('ngram_heads_vocab_sizes', (16,), 'i64', 'peso'), b('ngram_heads_offsets', (16,), 'i64', 'peso')
    ids_h = b('engram.ids', (M, 16), 'i64', 'entrada')
    slots = b('engram.slots', (M, 16), 'i32', 'entrada')
    quente = b('engram.nivel_quente', (ns * ENGRAM_LINHA_BYTES,), 'fp8', 'entrada')
    escala = b('engram.escala', (1,), 'f32', 'entrada')
    w_key, w_val = b('key_proj.weight', (C, H), 'fp8', 'peso'), b('value_proj.weight', (H, H), 'fp8', 'peso')
    s_key, s_val = b('key_proj.weight_scale', (C,), 'f32', 'peso'), b('value_proj.weight_scale', (H,), 'f32', 'peso')
    w_nk, w_nq, w_nc = (b(n + '.weight', (C,), 'bf16', 'peso') for n in ('norm_key', 'norm_query', 'norm_conv'))
    w_conv = b('conv1d.weight', (C, 4), 'bf16', 'peso')
    historico = b('ple_conv_state', (B, C, PLE_A16_JANELA), 'bf16', 'estado')
    ids = b('ngram.ids', (M, 16), 'i64')
    emb = b('embedding', (M, H), 'bf16')
    key, val = b('key', (M, C), 'f32'), b('value', (M, H), 'f32')
    key_n, qry_n = b('key.norm', (M, C), 'f32'), b('query.norm', (M, C), 'f32')
    gated, normed, conv_y = b('gated.f32', (M, C), 'f32'), b('conv.entrada', (M, C), 'f32'), b('conv.saida', (M, C), 'f32')
    t0 = len(c.tarefas)
    c.tarefa(prefixo + '.hash', Opcode.PLE_HASH,
             acessos=(A(ids_in.id, Modo.LER, 0, M), A(ctx.id, Modo.LER, 0, 2 * B), A(starts.id, Modo.LER, 0, B + 1),
                      A(mult.id, Modo.LER, 0, 3), A(sizes.id, Modo.LER, 0, 16), A(offs.id, Modo.LER, 0, 16),
                      A(ids.id, Modo.GRAVAR, 0, 16 * M)),
             parametros={'M': M, 'ENTRADA_ISOLADA': 1, 'NGRAM': 3, 'HEADS_NGRAM': 8, 'PARTES': B, 'EOS': EOS_PLE,
                         'CORPO': CORPO_PLE_LITERAL})
    c.tarefa(prefixo + '.engram.gather', Opcode.PLE_GATHER,
             acessos=(A(ids.id, Modo.LER, 0, 16 * M), A(ids_h.id, Modo.LER, 0, 16 * M), A(slots.id, Modo.LER, 0, 16 * M),
                      A(quente.id, Modo.LER, 0, quente.elementos), A(escala.id, Modo.LER, 0, 1),
                      A(emb.id, Modo.GRAVAR, 0, M * H)),
             parametros={'M': M, 'ENTRADA_ISOLADA': 1, 'CORPO': CORPO_PLE_LITERAL})
    _gemm_ple(c, prefixo + '.key_proj', emb, w_key, key, m=M, n=C, k=H, escala=s_key)
    _gemm_ple(c, prefixo + '.value_proj', emb, w_val, val, m=M, n=H, k=H, escala=s_val)
    _norma_ple(c, prefixo + '.norm_key', key, w_nk, key_n, m=M, corpo=CORPO_NORMA_PLE)
    _norma_ple(c, prefixo + '.norm_query', x, w_nq, qry_n, m=M, corpo=CORPO_NORMA_PLE)
    for r in range(M):
        c.tarefa('%s.gate.r%d' % (prefixo, r), Opcode.PLE_GATE, requisicao=r // q,
                 acessos=(A(key_n.id, Modo.LER, r * C, C), A(qry_n.id, Modo.LER, r * C, C),
                          A(val.id, Modo.LER, r * H, H), A(gated.id, Modo.GRAVAR, r * C, C)),
                 parametros={'HC': 4, 'HIDDEN': H})
    _norma_ple(c, prefixo + '.norm_conv', gated, w_nc, normed, m=M, corpo=CORPO_NORMA_PLE)
    for r in range(M if prefill else B):
        req = r // q if prefill else r
        for c0 in range(0, C, PLE_A16_CANAIS_CONV):
            n = min(PLE_A16_CANAIS_CONV, C - c0)
            c.tarefa('%s.conv.a16.r%d.c%d' % (prefixo, r, c0), Opcode.CONVOLUCAO, requisicao=req, inicio=c0,
                     quantidade=n,
                     acessos=tuple(A(normed.id, Modo.LER, (r if prefill else r * q + j) * C + c0, n)
                                   for j in range(1 if prefill else q))
                     + (A(w_conv.id, Modo.LER, c0 * 4, n * 4),
                        A(historico.id, Modo.LER_GRAVAR, (req * C + c0) * PLE_A16_JANELA, n * PLE_A16_JANELA))
                     + tuple(A(conv_y.id, Modo.GRAVAR, (r if prefill else r * q + j) * C + c0, n)
                             for j in range(1 if prefill else q)),
                     parametros={'KERNEL': 4, 'DILATACAO': 3, 'CANAIS': C,
                                 **({'TAMANHO': q} if q > 1 and not prefill else {})})
    for r in range(M):
        c.tarefa('%s.residual.r%d' % (prefixo, r), Opcode.PLE_RESIDUAL, requisicao=r // q,
                 acessos=(A(x.id, Modo.LER, r * C, C), A(gated.id, Modo.LER, r * C, C), A(conv_y.id, Modo.LER, r * C, C),
                          A(x2.id, Modo.GRAVAR, r * C, C)),
                 parametros={'CORPO': CORPO_BF16_PLE})
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'entrada': x.id, 'saida': x2.id,
            'estados': [historico.id], 'engram_slots': ns}


def emitir_ple_camada1(c, x, x2, pp, *, prefixo=ALIAS_PLE):
    """Emite o PLE da camada 1 no construtor: lê X (M x 10240 BF16) e escreve X''.

    Bindings: pesos/tabela/constantes hash readonly; controles do caller
    (input_ids I64, query_start_loc/slots/has/aceites I32) entradas readonly;
    pools ngram (I64) e conv (BF16) estados versionados (snapshot/conv → publisher).

    @param c: construtor do grafo
    @param x: resíduo X [M][10240] (BF16; F32 com o HC W8A16 do gfx1151)
    @param x2: X'' [M][10240], no mesmo dtype de X
    @param pp: plano de plano_ple_u3
    @param prefixo: alias do PLE
    @return: dict com ids e buffers do PLE
    @throws ValueError: forma ou dtype fora do contrato
    @llmdoc PORTE-395: com o HC W8A16 (§9.qsahc) o resíduo do target é F32 e o PLE lê X e grava X'' em F32. O key
        [M][10240] e o value [M][2560] saem do CORPO 4 W8A16 em F32 (A4.1 da STUBS §9.serve, pesos INT8 por canal +
        escala F32 sobre o embedding BF16 do gather). No decode q1/q4 e no prefill B1/T16,32,64 a PLE inteira
        usa a16 com gather Engram (`_emitir_ple_camada1_a16`), sem tabela n-gram inteira.
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    from runtime.norma_hc_atom_mi300 import emitir_norma_hc, hc_w8a16_395_atual, plano_norma
    B, q, M, S = pp['B'], pp['q'], pp['M'], pp['slots']
    C, H, cn, cc = pp['canais'], pp['hidden'], pp['cap_ngram'], pp['cap_conv']
    residuo = 'f32' if hc_w8a16_395_atual() else 'bf16'
    if residuo == 'f32' and (q in (1, 4) or B == 1 and q in (16, 32, 64)):
        # gfx1151: decode, verify e prefill a16 compartilham histórico e gather Engram.
        return _emitir_ple_camada1_a16(c, x, x2, pp, prefixo=prefixo)
    if x.forma != (M, C) or x2.forma != (M, C) or x.dtype != residuo or x2.dtype != residuo:
        raise ValueError('PLE U3 exige X/X\'\' M x 10240 no dtype do resíduo HC (%s)' % residuo)
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    ids_in = b('input_ids', (M,), 'i64', 'entrada')
    starts = b('query_start_loc', (B + 1,), 'i32', 'entrada')
    s_in, s_out = b('slot_in', (B,), 'i32', 'entrada'), b('slot_out', (B,), 'i32', 'entrada')
    has, aceites = b('has_initial_state', (B,), 'i32', 'entrada'), b('num_accepted', (B,), 'i32', 'entrada')
    mult = b('layer_multipliers', (3,), 'i64', 'peso')
    sizes, offs = b('ngram_heads_vocab_sizes', (16,), 'i64', 'peso'), b('ngram_heads_offsets', (16,), 'i64', 'peso')
    tabela = b('ngram_embedding.weight', (320001536, 160), 'fp8', 'peso')
    escala = b('ngram_embedding.weight_scale', (1,), 'f32', 'peso')
    # gfx1151 fora do a16: key/value W8A16 F32 e restante do gfx942; q1/q4 e prefill B1 já retornaram acima.
    w8 = residuo == 'f32'
    w_key = b('key_proj.weight', (C, H), 'fp8' if w8 else 'bf16', 'peso')
    w_val = b('value_proj.weight', (H, H), 'fp8' if w8 else 'bf16', 'peso')
    s_key = b('key_proj.weight_scale', (C,), 'f32', 'peso') if w8 else None
    s_val = b('value_proj.weight_scale', (H,), 'f32', 'peso') if w8 else None
    w_nk, w_nq, w_nc = (b(n + '.weight', (C,), residuo if n == 'norm_query' else 'bf16', 'peso')
                        for n in ('norm_key', 'norm_query', 'norm_conv'))
    w_conv = b('conv1d.weight', (C, 4), 'bf16', 'peso')
    pool_ng = b('ple_ngram_state', (S, cn), 'i64', 'estado')
    pool_cv = b('ple_conv_state', (S, C, cc), 'bf16', 'estado')
    snap_ng, ctx = b('ngram.snapshot', (B, cn), 'i64'), b('ngram.context', (B, 2), 'i64')
    ids = b('ngram.ids', (M, 16), 'i64')
    emb32, emb = b('embedding.f32', (M, H), 'f32'), b('embedding', (M, H), 'bf16')
    key, val = b('key', (M, C), 'f32' if w8 else 'bf16'), b('value', (M, H), 'f32' if w8 else 'bf16')
    key_n, qry_n = b('key.norm', (M, C), 'bf16'), b('query.norm', (M, C), 'bf16')
    gated32, gated = b('gated.f32', (M, C), 'f32'), b('gated', (M, C), 'bf16')
    normed, conv_y = b('conv.entrada', (M, C), 'bf16'), b('conv.saida', (M, C), 'bf16')
    snap_cv, saida = b('conv.snapshot', (B, C, cc), 'bf16'), b('saida', (M, C), 'bf16')
    controles = lambda: (A(starts.id, Modo.LER, 0, B + 1), A(s_in.id, Modo.LER, 0, B), A(s_out.id, Modo.LER, 0, B),
                         A(has.id, Modo.LER, 0, B), A(aceites.id, Modo.LER, 0, B))
    pub = lambda fase, cap, spec: {'ENTRADA_ISOLADA': fase, 'M': M, 'PARTES': B, 'CONTEXTO': cap,
                                   'K_QUANTIDADE': cap if spec else (2 if fase == 1 else 9), 'EOS': EOS_PLE,
                                   'CORPO': CORPO_PUBLICAR_PLE}
    t0 = len(c.tarefas)
    # 1. ngram: snapshot + publisher (advance_ngram_state) → contexto do hash.
    c.tarefa(prefixo + '.ngram.snapshot', Opcode.COPIAR, acessos=(A(pool_ng.id, Modo.LER, 0, pool_ng.elementos),
             A(s_in.id, Modo.LER, 0, B), A(snap_ng.id, Modo.GRAVAR, 0, B * cn)), parametros={'CORPO': CORPO_SNAPSHOT_PLE})
    c.tarefa(prefixo + '.ngram.publicar', Opcode.PUBLICAR_ESTADO,
             acessos=(A(ids_in.id, Modo.LER, 0, M), A(snap_ng.id, Modo.LER, 0, B * cn),
                      A(pool_ng.id, Modo.LER_GRAVAR, 0, pool_ng.elementos)) + controles()
             + (A(ctx.id, Modo.GRAVAR, 0, 2 * B),), parametros=pub(1, cn, pp['spec']))
    # 2. hash + gather FP8 (BF16 em F32) + publicação BF16 (copy_ do caller).
    c.tarefa(prefixo + '.hash', Opcode.PLE_HASH,
             acessos=(A(ids_in.id, Modo.LER, 0, M), A(ctx.id, Modo.LER, 0, 2 * B), A(starts.id, Modo.LER, 0, B + 1),
                      A(mult.id, Modo.LER, 0, 3), A(sizes.id, Modo.LER, 0, 16), A(offs.id, Modo.LER, 0, 16),
                      A(ids.id, Modo.GRAVAR, 0, 16 * M)),
             parametros={'M': M, 'ENTRADA_ISOLADA': 1, 'NGRAM': 3, 'HEADS_NGRAM': 8, 'PARTES': B, 'EOS': EOS_PLE,
                         'CORPO': CORPO_PLE_LITERAL})
    c.tarefa(prefixo + '.lookup', Opcode.PLE_GATHER,
             acessos=(A(ids.id, Modo.LER, 0, 16 * M), A(tabela.id, Modo.LER, 0, tabela.elementos),
                      A(escala.id, Modo.LER, 0, 1), A(emb32.id, Modo.GRAVAR, 0, M * H)),
             parametros={'M': M, 'ENTRADA_ISOLADA': 1, 'CORPO': CORPO_PLE_LITERAL})
    for r in range(M):
        c.tarefa('%s.embedding.bf16.r%d' % (prefixo, r), Opcode.COPIAR, quantidade=H,
                 acessos=(A(emb32.id, Modo.LER, r * H, H), A(emb.id, Modo.GRAVAR, r * H, H)),
                 parametros={'CORPO': CORPO_BF16_PLE})
    # 3. projeções key/value BF16 e normas Gemma (key/conv genérica, query árvore HC).
    _gemm_ple(c, prefixo + '.key_proj', emb, w_key, key, m=M, n=C, k=H,
              ordem_hipblaslt=pp.get('key_ordem_hipblaslt', False), escala=s_key)
    _gemm_ple(c, prefixo + '.value_proj', emb, w_val, val, m=M, n=H, k=H, escala=s_val)
    _norma_ple(c, prefixo + '.norm_key', key, w_nk, key_n, m=M, corpo=CORPO_NORMA_PLE)
    if residuo == 'f32':  # HC W8A16 do gfx1151: a norma do query lê o resíduo F32 (NORMA CORPO 1, §9.qsahc)
        from runtime.norma_hc_atom_mi300 import emitir_norma_hc_w8a16_395
        emitir_norma_hc_w8a16_395(c, prefixo + '.norm_query', x, w_nq, qry_n, tokens=M)
    else:
        emitir_norma_hc(plano_norma(tokens=M), c, x, w_nq, qry_n, prefixo=prefixo + '.norm_query.')
    # 4. gate literal por token (F32 BF16-arredondado) + publicação BF16.
    fus = bool(pp.get('fusoes_cdna4'))
    for r in range(M):
        c.tarefa('%s.gate.r%d' % (prefixo, r), Opcode.PLE_GATE,
                 acessos=(A(key_n.id, Modo.LER, r * C, C), A(qry_n.id, Modo.LER, r * C, C),
                          A(val.id, Modo.LER, r * H, H), A(gated32.id, Modo.GRAVAR, r * C, C))
                 + ((A(gated.id, Modo.GRAVAR, r * C, C),) if fus else ()),
                 parametros={'ENTRADA_ISOLADA': 1, 'HC': 4, 'HIDDEN': H, 'CORPO': CORPO_PLE_LITERAL})
        if fus:
            continue
        c.tarefa('%s.gated.bf16.r%d' % (prefixo, r), Opcode.COPIAR, quantidade=C,
                 acessos=(A(gated32.id, Modo.LER, r * C, C), A(gated.id, Modo.GRAVAR, r * C, C)),
                 parametros={'CORPO': CORPO_BF16_PLE})
    _norma_ple(c, prefixo + '.norm_conv', gated, w_nc, normed, m=M, corpo=CORPO_NORMA_PLE)
    # 5. conv lendo a janela do pool (antes do publisher) e publisher conv por snapshot.
    nome_conv = '%s.conv.req%d.c%d' if pp['bloco_conv'] == 2560 else '%s.conv640.req%d.c%d'  # PACOTE-PLE: classe própria
    for r in range(B):
        for c0 in range(0, C, pp['bloco_conv']):
            n = pp['bloco_conv']
            c.tarefa(nome_conv % (prefixo, r, c0), Opcode.CONVOLUCAO, requisicao=r, inicio=c0, quantidade=n,
                     acessos=(A(normed.id, Modo.LER, r * q * C, q * C), A(w_conv.id, Modo.LER, 0, 4 * C),
                              A(pool_cv.id, Modo.LER, 0, pool_cv.elementos), A(starts.id, Modo.LER, r, 2),
                              A(s_in.id, Modo.LER, r, 1), A(s_out.id, Modo.LER, r, 1), A(has.id, Modo.LER, r, 1),
                              A(aceites.id, Modo.LER, r, 1))
                     + tuple(A(conv_y.id, Modo.GRAVAR, (r * q + j) * C + c0, n) for j in range(q)),
                     parametros={'CANAIS': C, 'KERNEL': 4, 'DILATACAO': 3, 'CONTEXTO': q, 'TAMANHO': cc,
                                 'LOTE_BUFFER': S, 'ACEITES_BUFFER': int(pp['spec']), 'PARTES': B,
                                 'CORPO': CORPO_CONV_PLE_POOL})
    c.tarefa(prefixo + '.conv.snapshot', Opcode.COPIAR, acessos=(A(pool_cv.id, Modo.LER, 0, pool_cv.elementos),
             A(s_in.id, Modo.LER, 0, B), A(snap_cv.id, Modo.GRAVAR, 0, B * C * cc)), parametros={'CORPO': CORPO_SNAPSHOT_PLE})
    nf = pp.get('faixas_publicar')
    if nf:
        # PACOTE-PLE: uma publicação por faixa de canais [c0, c0+n) (inicio/quantidade da tarefa); o pool declara a
        # faixa VIRTUAL canal-major [c0*S*cc, +n*S*cc): as faixas são disjuntas e cobrem o pool, e toda outra tarefa
        # do pool (snapshot, conv) o declara inteiro, então as dependências são as mesmas da publicação única.
        n = C // nf
        for c0 in range(0, C, n):
            c.tarefa('%s.conv.publicar.f%d' % (prefixo, c0), Opcode.PUBLICAR_ESTADO, inicio=c0, quantidade=n,
                     acessos=(A(normed.id, Modo.LER, 0, M * C), A(snap_cv.id, Modo.LER, 0, B * C * cc),
                              A(pool_cv.id, Modo.LER_GRAVAR, c0 * S * cc, n * S * cc)) + controles(),
                     parametros=pub(2, cc, pp['spec']))
    else:
        c.tarefa(prefixo + '.conv.publicar', Opcode.PUBLICAR_ESTADO,
                 acessos=(A(normed.id, Modo.LER, 0, M * C), A(snap_cv.id, Modo.LER, 0, B * C * cc),
                          A(pool_cv.id, Modo.LER_GRAVAR, 0, pool_cv.elementos)) + controles(),
                 parametros=pub(2, cc, pp['spec']))
    # 6. soma gated + conv e soma externa X + PLE (BF16 RNE).
    for r in range(M):
        c.tarefa('%s.soma.r%d' % (prefixo, r), Opcode.SOMAR, quantidade=C,
                 acessos=(A(gated.id, Modo.LER, r * C, C), A(conv_y.id, Modo.LER, r * C, C),
                          A(saida.id, Modo.GRAVAR, r * C, C))
                 + ((A(x.id, Modo.LER, r * C, C), A(x2.id, Modo.GRAVAR, r * C, C)) if fus else ()),
                 parametros={'CORPO': CORPO_BF16_PLE})
        if fus:
            continue
        c.tarefa('%s.soma_externa.r%d' % (prefixo, r), Opcode.SOMAR, quantidade=C,
                 acessos=(A(x.id, Modo.LER, r * C, C), A(saida.id, Modo.LER, r * C, C),
                          A(x2.id, Modo.GRAVAR, r * C, C)), parametros={'CORPO': CORPO_BF16_PLE})
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'entrada': x.id, 'saida': x2.id,
            'estados': [pool_ng.id, pool_cv.id]}



def grafo_ple_camada1(*, requests, tokens_request, slots, ple_spec, ple_caps):
    """Lista só do PLE da camada 1 (mesmas tarefas de emitir_ple_camada1) para a prova por frame PLE.

    X (`<attn1>.hyper_input`) é entrada readonly e X'' (`.hyper_input.ple`) a saída, como no
    segmento 2 de grafo_camada_48; sem HC/GDN.
    """
    from grafo.descritores import Construtor, Grafo, Opcode
    p = plano_gdn_u3(requests=requests, tokens_request=tokens_request, slots=slots)
    pp = plano_ple_u3(p, ple_spec=ple_spec, ple_caps=ple_caps)
    c = Construtor()
    x = c.buffer(ALVO_PLE + '.hyper_input', (p['M'], 10240), 'bf16', 'entrada')
    x2 = c.buffer(ALVO_PLE + '.hyper_input.ple', (p['M'], 10240), 'bf16', 'intermediario')
    info = emitir_ple_camada1(c, x, x2, pp)
    c.tarefa('fim', Opcode.FIM, dependencias=tuple(range(len(c.tarefas))))
    return Grafo(c.buffers, c.tarefas, {'prova': 'ple-camada1-u3b', 'plano_ple': pp, 'ple': [info],
                                        'limites': LIMITES_U3})

def acessos_virtuais_cdna4(graph):
    """Valida e classifica os dois scratch versionados do FLA gfx950.

    O ABI declara faixas VIRTUAIS por request (conv: request-major; FLA: VK por (hv, bloco, request) e core nas T
    linhas do request) para representar índices GPU dinâmicos.
    Só os CORPO3 e CORPO6 modo5 podem usar esse versionamento; todos os leitores
    precisam depender DIRETAMENTE de TODOS os escritores das faixas lidas, sem
    herdar uma dependência transitiva ou dispensar a checagem de RAW dos demais.
    """
    from grafo.descritores import Modo, Opcode
    nomes = {b.nome for b in graph.buffers}
    ids = {b.id: b for b in graph.buffers if b.nome.endswith(('.conv.saida', '.core_attn_out'))
           and b.nome.removesuffix('.conv.saida').removesuffix('.core_attn_out') + '.fla.state' in nomes}
    if not ids:
        return set()
    deps = [set(t.dependencias) for t in graph.tarefas]
    escritos = {i: [] for i in ids}
    for t in graph.tarefas:
        for a in t.acessos:
            if a.buffer not in ids or not a.modo & Modo.GRAVAR:
                continue
            conv = ids[a.buffer].nome.endswith('.conv.saida')
            if ((t.opcode, t.parametros.get('CORPO'), t.parametros.get('ENTRADA_ISOLADA')) !=
                    ((Opcode.CONVOLUCAO, CORPO_CONV_GDN_POOL, 5) if conv else
                     (Opcode.GDN_ATUALIZAR, CORPO_GDN_FLA_CDNA4, None))):
                raise ValueError('Scratch GDN gfx950 com escritor fora do corpo versionado: ' + t.nome)
            T = t.parametros.get('CONTEXTO', -1)
            if conv and (a.inicio, a.quantidade) != ((t.requisicao * 10240 + t.inicio) * T, t.quantidade * T):
                raise ValueError('Conv FLA exige a saída na faixa virtual request-major (r*10240+c0)*T da sua '
                                 'faixa de canais')
            if conv and len(t.acessos) != 8:
                raise ValueError('Conv FLA exige oito acessos no contrato gfx950')
            if not conv and (a.quantidade != 32 or len(t.acessos) != 10 + t.parametros.get('TAMANHO', -1)):
                raise ValueError('FLA exige oito controles, T faixas de 32 colunas no core e as faixas k/v')
            if not conv and a.inicio // 6144 // t.parametros['TAMANHO'] != t.requisicao:
                raise ValueError('FLA exige o core só nas linhas do próprio request (DEF-FLA-NORMA)')
            escritos[a.buffer].append((a.inicio, a.fim, t.id))
    if any(not fx for fx in escritos.values()):
        raise ValueError('Scratch GDN gfx950 sem escritor')
    import bisect
    faixas = {}
    for i, registros in escritos.items():
        por_inicio = {}
        for ini, fim, tid in registros:
            por_inicio.setdefault(ini, []).append((fim, tid))
        faixas[i] = (sorted(por_inicio), por_inicio)
    for t in graph.tarefas:
        for a in t.acessos:
            if a.buffer not in ids:
                continue
            starts, por_inicio = faixas[a.buffer]
            pos = max(0, bisect.bisect_right(starts, a.inicio) - 1)
            while pos < len(starts) and starts[pos] < a.fim:
                ini = starts[pos]
                for fim, escritor in por_inicio[ini]:
                    if escritor == t.id or fim <= a.inicio:
                        continue
                    if escritor < t.id and escritor not in deps[t.id]:
                        raise ValueError('Scratch GDN gfx950 sem dependência direta entre versões: ' + t.nome)
                    if escritor > t.id and a.modo & Modo.LER:
                        raise ValueError('Scratch GDN gfx950 lido antes da versão final: ' + t.nome)
                pos += 1
    return set(ids)


SUFIXOS_ESTADO = ('.conv_state', '.fla.state', '.replayssm.ckpt', '.replayssm.buf_k', '.replayssm.buf_u',
                  '.replayssm.buf_g', '.reconstruir.inicial', '.recorrencia.estado', '.ple_ngram_state', '.ple_conv_state',
                  '.rec.anel', '.rec.registros_k', '.rec.checkpoint', '.rec.erro', '.rec.decaimento')


def grafo_camada_48(*, requests, tokens_request, draft=True, segmento=None, camadas_gdn=CAMADAS_GDN,
                    validar_estrutura=True, ple=True, ple_spec=None, ple_caps=None, ple_key_ordem_hipblaslt=False,
                    **plano):
    """Lista U3: HC U2 das 48 camadas (+draft) com as camadas GDN dentro da lista.

    Por camada GDN: HC(attn mix) → GDN → HC(combine, no segmento seguinte) → HC(mlp mix)
    → [MoE externo] → HC(combine) → ... QSA (camadas 3,7,..,47 e draft) e MoE ficam como
    `.bloco.saida` de entrada readonly (LIMITES_U3['fronteiras_externas']).
    R33: delega ao gerador único do passo (passo_composto_r33_mi300.grafo_passo_composto)
    com o subconjunto U3/U3b; mesma emissão, ordem e metadados.
    """
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto
    return grafo_passo_composto(requests=requests, tokens_request=tokens_request, draft=draft, segmento=segmento,
                                camadas_gdn=camadas_gdn, ple=ple, ple_spec=ple_spec, ple_caps=ple_caps,
                                ple_key_ordem_hipblaslt=ple_key_ordem_hipblaslt, validar_estrutura=validar_estrutura, prova='camada-48-u3-gdn', limites=LIMITES_U3,
                                **plano)


# ---------------------------------------------------------------------------
# U3b: partição do passo em lançamentos persistentes finitos pelo teto de
# tarefas do backend (0 < ntarefas < LIMITE_TAREFAS_MAXIMO, FIM incluído).
LIMITE_TAREFAS_MAXIMO = 1048576  # D-R32-2; espelho de runtime/backend_capturado.py e native/<alvo>/grafo_host.h


# Projeções U4/U5 (blocos hoje externos) para planejar a partição já com QSA e MoE
# na mesma lista. MoE: tabela de tarefas_moe_por_camada (frente U5, branch r32-u5-moe,
# docs/entregas/UNIFICACAO-U5-MOE-R32.md §7, G por M). QSA: fórmula de
# tarefas_qsa_por_camada (frente U4, runtime/qsa_composto_u4_mi300.py) =
# 1032*ceil(M/16) + 61*M + 3. São projeções de planejamento, não contratos.
MOE_U5_POR_CAMADA = {1: 1332, 2: 2547, 3: 1962, 4: 2577, 5: 1692, 6: 2007, 7: 2322, 8: 2637,
                     12: 1737, 16: 2277, 20: 2934, 24: 3474, 28: 4014, 32: 4554}


def projecao_qsa_u4(M):
    return 1032 * ((M + 15) // 16) + 61 * M + 3


def tarefas_por_segmento(*, requests, tokens_request, draft=True, ple=True, camadas_gdn=CAMADAS_GDN,
                         ple_spec=None, ple_caps=None, com_u4=False, com_u5=False, **plano):
    """Contagem analítica por fronteira HC (sem FIM): injetar do módulo anterior + mix + bloco na lista."""
    from runtime.norma_hc_atom_mi300 import _segmentos_hc, alvos_hc_48, tarefas_hc_por_modulo
    p = plano_gdn_u3(requests=requests, tokens_request=tokens_request, **plano)
    pp = plano_ple_u3(p, ple_spec=ple_spec, ple_caps=ple_caps) if ple else None
    M, gdn, out = p['M'], set(camadas_gdn), []
    for seg in _segmentos_hc(alvos_hc_48(draft=draft)):
        alvo = seg['mix']
        hc = tarefas_hc_por_modulo(M, final=alvo.ramo == 'final')
        n = hc['total'] - hc['HC_INJETAR'] + (5 * M if seg['combine'] is not None else 0)
        if alvo.modelo == 'target' and alvo.ramo == 'attn_hyper_connection' and alvo.camada in gdn:
            n += tarefas_gdn_por_camada(p)['total']
        if pp is not None and alvo.alias == ALVO_PLE:
            n += tarefas_ple(pp)['total']
        if com_u5 and alvo.ramo == 'mlp_hyper_connection':
            n += MOE_U5_POR_CAMADA[M]
        if com_u4 and alvo.ramo == 'attn_hyper_connection' and (alvo.modelo != 'target' or alvo.camada not in gdn):
            n += projecao_qsa_u4(M)
        out.append(n)
    return out


def particionar_passo(*, requests, tokens_request, limite=LIMITE_TAREFAS_MAXIMO, **kw):
    """Faixas contíguas de segmentos (inicio, fim) com o menor número de lançamentos.

    Guloso por prefixo máximo: para partição contígua com teto por parte, é ótimo
    em número de partes. Cada parte é grafo_camada_48(segmento=(inicio, fim)).
    """
    if type(limite) is not int or not 2 <= limite <= LIMITE_TAREFAS_MAXIMO:
        raise ValueError('Teto de tarefas inválido')
    cont = tarefas_por_segmento(requests=requests, tokens_request=tokens_request, **kw)
    faixas, inicio, soma = [], 0, 0
    for s, n in enumerate(cont):
        if n + 1 >= limite:
            raise ValueError('Segmento %d sozinho excede o teto de tarefas' % s)
        if soma + n + 1 >= limite:  # FIM do lançamento
            faixas.append((inicio, s, soma + 1))
            inicio, soma = s, 0
        soma += n
    faixas.append((inicio, len(cont), soma + 1))
    return {'B': requests, 'T': tokens_request, 'tarefas_lista_inteira': sum(cont) + 1,
            'lancamentos': len(faixas), 'faixas': [(a, b) for a, b, _ in faixas],
            'tarefas_por_lancamento': [n for _, _, n in faixas], 'limite': limite}


def planejar_vinculos_u3(graph):
    """(elementos, dtype, imutavel) por buffer; endereços vêm do caller."""
    codigo = {'f32': 1, 'bf16': 2, 'fp8': 3, 'i32': 4, 'i64': 5}
    return [(b.elementos, codigo[b.dtype], int(b.categoria in ('peso', 'entrada'))) for b in graph.buffers]


def conferir_lista_u3(graph):
    """Auditoria linear independente do Construtor/C++.

    Ativações: writer único por faixa e RAW direto (regra U2). Estados (SUFIXOS_ESTADO):
    todo par sobreposto com escrita exige dependência direta do posterior ao anterior.
    """
    from grafo.descritores import Modo
    import bisect
    estado = ({b.id for b in graph.buffers if b.nome.endswith(SUFIXOS_ESTADO)}
              | acessos_virtuais_cdna4(graph))
    deps = [set(t.dependencias) for t in graph.tarefas]
    for t in graph.tarefas:
        if any(d >= t.id for d in t.dependencias):
            raise ValueError('Ids não topológicos: ' + t.nome)
    escritas, est = {}, {}
    for t in graph.tarefas:
        for a in t.acessos:
            cat = graph.buffers[a.buffer].categoria
            if cat in ('peso', 'entrada'):
                if a.modo & Modo.GRAVAR:
                    raise ValueError('Escrita em buffer readonly: ' + t.nome)
                continue
            if a.buffer in estado:
                est.setdefault(a.buffer, []).append((a.inicio, a.fim, t.id, int(a.modo)))
            elif a.modo == Modo.LER_GRAVAR:
                raise ValueError('Ativação U3 recusa leitura-escrita: ' + t.nome)
            elif a.modo & Modo.GRAVAR:
                escritas.setdefault(a.buffer, []).append((a.inicio, a.fim, t.id))
    for fx in escritas.values():
        fx.sort()
        for (a0, a1, _), (b0, b1, _) in zip(fx, fx[1:]):
            if b0 < a1:
                raise ValueError('Writer duplo por faixa de ativação')
    starts = {b: [f[0] for f in fx] for b, fx in escritas.items()}
    raw = 0
    for t in graph.tarefas:
        for a in t.acessos:
            if (not a.modo & Modo.LER or a.buffer in estado
                    or graph.buffers[a.buffer].categoria in ('peso', 'entrada')):
                continue
            fx = escritas.get(a.buffer, [])
            i = max(0, bisect.bisect_right(starts.get(a.buffer, []), a.inicio) - 1)
            cursor = a.inicio
            while i < len(fx) and fx[i][0] < a.fim:
                s0, s1, w = fx[i]
                i += 1
                if s1 <= a.inicio:
                    continue
                if s0 > cursor or w not in deps[t.id]:
                    raise ValueError('Leitura sem writer predecessor direto: ' + t.nome)
                cursor = max(cursor, s1)
                raw += 1
            if cursor < a.fim:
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
                if o[2] != r[2] and (o[3] | r[3]) & Modo.GRAVAR:
                    depois, antes = max(o[2], r[2]), min(o[2], r[2])
                    if antes not in deps[depois]:
                        raise ValueError('Estado sem dependência direta entre versões: '
                                         + graph.tarefas[depois].nome)
                    versoes += 1
            vivos.append(r)
            ativos = vivos
    return {'writers_ativacao': sum(len(f) for f in escritas.values()), 'leituras_raw': raw,
            'conflitos_estado_ordenados': versoes, 'buffers_estado': len(est)}


def lancamentos_por_passo():
    """Contagem estática de children persistentes por passo de decode (leitura dos owners, sem GPU).

    U2: 1 child por fronteira de bloco HC (97 target + 3 draft). U3-GDN: as 36 fronteiras
    attn GDN deixam de ser fronteira; restam as externas 12 QSA + 48 MoE no target
    (60 blocos → 61 children) e QSA + MoE no draft (2 blocos → 3 children).
    """
    externos_target = len(CAMADAS_QSA) + _CAMADAS
    return {'U2': {'target': 97, 'draft': 3, 'total': 100},
            # U3 (R31): 61 target contava a fronteira PLE da camada 1 como pendente (+1 real).
            'U3_GDN': {'target': externos_target + 1, 'draft': 3, 'total': externos_target + 4},
            # U3b: PLE dentro da lista; as fronteiras restantes são só QSA/MoE externos.
            'U3b_PLE': {'target': externos_target + 1, 'draft': 3, 'total': externos_target + 4,
                        'fronteira_ple': False},
            # Com U4+U5 na lista: 1 lançamento por passo, 2 em B5-B8 x T4 pelo teto de tarefas
            # (particionar_passo(com_u4=True, com_u5=True)); U6 (saída/MTP) ainda externo.
            'U4_U5_projecao': 'particionar_passo',
            'removidos_por_camada_gdn': ['child conv da conv GDN efetiva',
                                         'child GDN_RECONSTRUIR da reconstrução ReplaySSM',
                                         'kernel Triton de publicação do estado ReplaySSM',
                                         'recorrência ReplaySSM Original', 'densas QKVZBA/out e quantizações PTPC',
                                         'gated RMSNorm', 'fronteira HC attn (1 child U2)'],
            'nota': 'contagem estática; latência/ocupação só por medição GPU'}


def atrasar_reconstrucao(g):
    """F2 (opt-in --cadeia-reconstruir-tardio; só ordem na lista, mesma aritmética): as raízes GDN_RECONSTRUIR (f0)
    da camada GDN L ganham uma dependência da primeira tarefa (menor id) da camada L-1 da mesma lista.

    Perfil F1 (t1, core v3): as 1680 f0 são raízes e liberam 13 440 f1 logo no início; a primeira fatia GSU da cadeia HC
    (filha da norma L1) fica atrás delas na fila FIFO por ~1,9 ms, embora a camada L só consuma o estado reconstruído
    no update GDN dela. Com a âncora, a reconstrução da camada L entra na fila quando a cadeia chega à camada L-1
    (~1 camada de folga). Camadas sem L-1 na lista continuam raízes. A dependência acrescentada é só de ordem: não muda
    acessos, corpos, nem as dependências RAW/WAR/WAW existentes; a lista continua acíclica (âncora com id menor)."""
    import re
    from dataclasses import replace
    from grafo.descritores import Grafo, Opcode
    primeira = {}
    padrao = re.compile(r'model\.layers\.(\d+)\.')
    for t in g.tarefas:
        m = padrao.match(t.nome)
        if m:
            primeira.setdefault(int(m.group(1)), t.id)
    tarefas = list(g.tarefas)
    alteradas = 0
    for i, t in enumerate(tarefas):
        if t.opcode != Opcode.GDN_RECONSTRUIR or not t.nome.endswith('.f0'):
            continue
        m = padrao.match(t.nome)
        ancora = primeira.get(int(m.group(1)) - 1) if m else None
        if ancora is None or ancora in t.dependencias:
            continue
        if ancora >= t.id:
            raise ValueError('Âncora da reconstrução tardia não precede %s' % t.nome)
        tarefas[i] = replace(t, dependencias=tuple(sorted(t.dependencias + (ancora,))))
        alteradas += 1
    if not alteradas:
        raise ValueError('--cadeia-reconstruir-tardio sem raiz GDN_RECONSTRUIR ancorável na lista')
    return Grafo(list(g.buffers), tarefas, dict(g.metadados, reconstruir_tardio=alteradas), g.grupos_cooperativos)

