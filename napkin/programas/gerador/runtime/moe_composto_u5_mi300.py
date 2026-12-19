"""U5-MoE: camada MoE FP8 (router, top-k, stage1/stage2 FP8 blockscale, shared expert BF16 e
combinação) das 48 camadas target (+ draft) dentro da lista persistente composta HC U2 + GDN U3.

Por camada, entre o mix HC(mlp) e o combine HC, sobre `mixed` (M x 2560 BF16):
  GEMM merged router+shared gate BF16 (CORPO40) → publicação BF16 + top-k AITER (CORPO41)
  → quant A 1x128 FNUZ + guardas de rotas/escalas (CORPO42) → GEMM gate/up FP8 por
  (token, slot, grupo de tiles) (CORPO43) → SiLU*up + quant inter (CORPO44) → GEMM down FP8
  (CORPO45) → soma F32 em ordem crescente de id (CORPO46); em paralelo, shared gate/up BF16
  (CORPO47) → SiLU AITER (CORPO48) → down BF16 (CORPO49); por fim sigmoid(gate)*shared +
  routed (CORPO50) → `<alias mlp>.bloco.saida` (M x 2560 BF16) consumido pelo HC_INJETAR.
Experts dinâmicos: os bancos W13/W2 e escalas são bindings readonly inteiros, resolvidos pelo
catálogo global [buffer, expert] (ConfigRuntime.enderecos_experts). Sem GPU/Torch: só
descritores, contagens e auditoria. Matemática: native/<alvo>/moe_composto_device.h.
Gfx1151 (PORTE-395): forma W4A16 MXFP4 da §9.moe (PORTE-GFX1151-STUBS.md) em quatro classes, com o compartilhado
como expert 512 dos bancos e a saída Y F32 (plano_moe_w4a16_395, _emitir_camada_moe_w4a16_395); forma W8A16 INT8 por
canal dos experts do MTP (§9.moe-w8, plano_moe_w8a16_395), com as mesmas classes e só o GATE_UP e o DOWN nos bancos
INT8 com escala F32.

@package napkin.programas.gerador.runtime
@llmdoc Responsabilidades: planos MoE por alvo (plano_moe_u5 FP8 do MI300, plano_moe_w4a16_395 e plano_moe_w8a16_395
    do gfx1151), emissão da camada (emitir_camada_moe), contagens e conferência da lista U5 (`conferir_lista_u5`, regras
    da U3). Os programas dos alvos CDNA não mudam com o gfx1151.
"""
from grafo.abi import (CORPO_MOE_ATIVAR, CORPO_MOE_COMBINAR, CORPO_MOE_DOWN, CORPO_MOE_GATE_UP,
                       CORPO_MOE_PROJECOES, CORPO_MOE_QUANT_A, CORPO_MOE_ROTEAR, CORPO_MOE_SHARED_ATIVAR,
                       CORPO_MOE_SHARED_COMBINAR, CORPO_MOE_SHARED_DOWN, CORPO_MOE_SHARED_GATE_UP)
from modelo.dimensoes_modelo import dimensao

MOE = dict(H=dimensao('OCULTO'), I=dimensao('MOE_INTERMEDIARIO'), E=dimensao('EXPERTS'), TOPK=dimensao('TOPK'),
           NPROJ=dimensao('MOE_LINHAS_ROTEADOR'), SW13=(10, 20), SW2=(20, 5))

# LADRILHO (P4, opt-in da lista --cadeia-p4ld-moe-g6; core --p4ld-moe-g6): no M4 do caminho por rota com onda, o
# gate/up em tarefas de 6 tiles alinhadas no W13 inteiro (13 de 6 + 1 de 2 por rota, 560 tarefas em vez de 400 de
# 8; a j0=36 atravessa gate|up como no ONDA12). Mesmo corpo p3_gate_up, mesmas tiles por wave: bits idênticos.
# No gfx950/grid512 opt-in, as 560 tarefas continuam independentes e ocupam pelo menos duas passadas da fila;
# não prometer uma onda física nem substituir por REUSO (corpos incompatíveis com o asm gfx950).
import contextlib as _contextlib
import contextvars as _contextvars
_MOE_G6 = _contextvars.ContextVar('ladrilho_moe_g6_p4', default=False)


@_contextlib.contextmanager
def moe_g6_ativo(ativo):
    if type(ativo) is not bool:
        raise ValueError('moe_g6 exige bool literal')
    tok = _MOE_G6.set(ativo or _MOE_G6.get())
    try:
        yield
    finally:
        _MOE_G6.reset(tok)


# P5-ESPERA-LEQUE (opt-in da lista --cadeia-moe-shared-apos-rotear; só ordem, core inalterado): no R78 a
# shared.ativar da linha r passa a depender também do rotear(_quant) da linha r. Sem isso a shared.down (160
# tarefas, folga ~60 µs até o down_combinar) fica pronta ~2 µs antes do leque rotear -> gate_up e toma 160 CTAs;
# no B2 (M=8) o leque tem 560 filhas e só ~430 CTAs livres: as ~130 últimas esperam a shared.down terminar
# (visibilidade do gate_up do CP 37 µs por camada, P2 §53). Com a aresta a shared.down entra na fila depois das
# filhas gate_up de todos os rotear. Mesmos acessos, corpos e contas: só a ordem de execução muda.
_MOE_SHARED_APOS_ROTEAR = _contextvars.ContextVar('p5_moe_shared_apos_rotear', default=False)


@_contextlib.contextmanager
def moe_shared_apos_rotear_ativo(ativo):
    if type(ativo) is not bool:
        raise ValueError('moe_shared_apos_rotear exige bool literal')
    tok = _MOE_SHARED_APOS_ROTEAR.set(ativo or _MOE_SHARED_APOS_ROTEAR.get())
    try:
        yield
    finally:
        _MOE_SHARED_APOS_ROTEAR.reset(tok)
# XCD-LARGO / ROTEAR-PARTES (P2 §161; opt-in da lista --cadeia-moe-rotear-partes P, core --moe-rotear-partes): o
# rotear_quant de cada linha (CORPO 41, 8 acessos, conferência no CORPO 59) vira P tarefas irmãs. A parte 0 roteia e
# quantiza os grupos [0, g1); as partes j = 1..P-1 (3 acessos: mixed, A FP8 e escala A da faixa) só quantizam os grupos
# [20j/P, 20(j+1)/P). Quem lê A/escala A espera todas as partes (dependências pelos acessos). 0 = lista de antes.
_MOE_ROTEAR_PARTES = _contextvars.ContextVar('xcd_moe_rotear_partes', default=0)
ROTEAR_PARTES_VALIDAS = (0, 2, 3, 4, 5, 10, 20)
# B2-PACOTE: só o target B2 (M = 8 tokens; servido pelo módulo alt) ganha com as partes (§161: t2c0p −0,27/−0,10 ms;
# o B1 M4 piora +0,06/+0,04). Em qualquer outro M a emissão ignora o contexto e a lista fica a de antes (byte a byte);
# no serving o ProdutorMoe só abre o contexto no target (ROTEAR_PARTES_FORMAS).
ROTEAR_PARTES_M = frozenset({8})
ROTEAR_PARTES_FORMAS = frozenset({('target', 8)})
ROTEAR_PARTES_SERVING = 5


@_contextlib.contextmanager
def moe_rotear_partes_ativo(partes):
    if type(partes) is not int or partes not in ROTEAR_PARTES_VALIDAS:
        raise ValueError('moe_rotear_partes exige int em %s' % (ROTEAR_PARTES_VALIDAS,))
    tok = _MOE_ROTEAR_PARTES.set(partes or _MOE_ROTEAR_PARTES.get())
    try:
        yield
    finally:
        _MOE_ROTEAR_PARTES.reset(tok)


def rotear_partes_efetivas(M):
    """Partes do rotear_quant para uma camada de M tokens: o contexto só vale em ROTEAR_PARTES_M (B2)."""
    return _MOE_ROTEAR_PARTES.get() if M in ROTEAR_PARTES_M else 0


def faixas_rotear_partes(partes, grupos=20):
    """Faixas de grupos de 128 [g0, g1) das partes do rotear_quant de uma linha."""
    return [(grupos * j // partes, grupos * (j + 1) // partes) for j in range(partes)]


GRUPOS_VALIDOS = (2, 4, 8, 10, 20, 40)
OPT_INS_PRODUCAO = ('shared_silu_aiter_literal', 'combinar_f32_sem_bf16_expert', 'router_pesos_aiter_literal',
                    'silu_trunc_ksplit_aiter', 'gemm_fp8_escala_fma_ck')
LIMITES_U5 = {
    'etapa': 'U5-MoE-camada-lista-unica',
    'inclui': ['MoE FP8 das 48 camadas target e do draft (camada lógica 48): projeções merged router+shared '
               'gate BF16 (CORPO40), publicação+top-k AITER literal (CORPO41), quant A 1x128 (CORPO42), '
               'gate/up FP8 blockscale (CORPO43), SiLU*up TRUNC ksplit + quant inter (CORPO44), '
               'down FP8 blockscale (CORPO45), combinação F32 sem BF16 por expert (CORPO46), shared expert '
               'BF16 gate/up, SiLU AITER, down (CORPO47-49) e combinação final (CORPO50)'],
    'opt_ins_producao': list(OPT_INS_PRODUCAO), 'shared_sigmoid_triton': False,
    'catalogo': 'ConfigRuntime.enderecos_experts [buffer, expert]: 512 experts contíguos por banco, readonly',
    'erro': 'latch local da tarefa (códigos da produção) → ControleGPU.erro=DESCRITOR_INVALIDO',
    'etapas_visitas_moe': 'removidas: a ordem entre estágios vem das dependências da lista, não de launches',
    'fronteiras_externas_restantes': {
        'QSA': 'attn das camadas 3,7,...,47 e do draft (U4)', 'PLE': 'camada 1',
        'saida': 'norma final/lm_head/argmax/MTP (U6)', 'commit': 'write_pos/aceites/rollback do ModelRunner'},
    'formas': 'decode M=B*T<=32 (B1-8 x T1/T4); H2560/I640/E512/top10',
    'reuso_arena': False, 'writer_unico_ativacoes': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}


def grupo_padrao(m):
    """Tiles FP8 por tarefa (divisor de 40): ~2400 tarefas GEMM roteadas por camada até M=8."""
    return 2 if m <= 2 else 4 if m <= 4 else 8 if m <= 8 else 20


def plano_agrupado_r78(m):
    """R78 pacote B (M>=4): RB rotas por bloco, Q tarefas-slot (o slot q faz os blocos q, q+Q, ...), tiles por
    tarefa no gate/up (GU) e no down (DN; a faixa do combinar é 16*DN colunas). Q cobre o número de blocos
    observado nos frames R35 (experts distintos por camada: média 23 em M4 a 75 em M32, máximo 119)."""
    # Tarefas por camada cabendo numa onda do grid 912 (diagnóstico R77b: a 2ª onda espera 100-150 µs):
    # Q slots (o slot q faz os blocos q, q+Q, ...), gate/up Q*80/GU (GU | 40), ativar Q, down Q*160/DN, combinar
    # por faixas de 64 colunas (40).
    rb = 4 if m <= 12 else 8
    return dict(RB=rb, Q=min(10 * m, 24 + 2 * m), GU=4 if m <= 8 else 8, DN=4 if m <= 8 else 16, FC=64)


# MOE-FUSAO F1: limites de mf_agrupar_lds (native/gfx950/moe_composto_device.h: MF_RMAX, MF_SLOTS).
AGRUPAR_FUNDIDO_RMAX, AGRUPAR_FUNDIDO_SLOTS = 160, 16
# MOE-SLOTS: tiles por unidade de transbordo (parâmetro HEAD_KV das tarefas 52/54; native/<alvo>/moe_composto*.h).
TRANSBORDO_GO_GU, TRANSBORDO_GO_DN = 4, 8


def unidades_transbordo(Q, R, tiles, g, t, go):
    """MOE-SLOTS: unidades (bloco, tile inicial, faixa de publicação) da tarefa t = q*(tiles/g) + j0/g; unidade k = t,
    t+T, ... (T = Q*tiles/g) < (R-Q)*UO, bloco Q + k/UO, tiles (k%UO)*GO, UO = tiles/GO (espelho de r78_transbordo)."""
    uo, T = tiles // go, Q * (tiles // g)
    if tiles % go or tiles % g or go % 4 or uo > T:
        raise ValueError('MoE transbordo: GO/g incompatíveis')
    return [(Q + k // uo, (k % uo) * go, k % uo) for k in range(t, max(R - Q, 0) * uo, T)]


def agrupado_no_grid(ag, grid):
    """X17 (B4/M16 gfx950): Q slots do AGRUPADO limitado para gate/up (Q*80/GU) e down (Q*160/DN)
    caberem numa onda do grid operacional. Q só reparte os blocos entre slots (o slot q faz q, q+Q, ...):
    cada bloco, a tabela e a ordem do combinar (expert crescente) não dependem de Q, logo os bits não
    mudam. Plano sem excesso é devolvido intacto (gfx942/608 preserva Q literal)."""
    if type(grid) is not int or grid <= 0:
        raise ValueError('Grid operacional MoE deve ser inteiro positivo')
    q = ag['Q']
    if q * 80 // ag['GU'] <= grid and q * 160 // ag['DN'] <= grid:
        return ag
    novo = min(q, grid * ag['GU'] // 80, grid * ag['DN'] // 160)
    if novo < 1:
        raise ValueError('Grid MoE insuficiente para um slot AGRUPADO')
    return dict(ag, Q=novo, Q_SEM_GRID=q, GRID=grid)


def plano_onda_608(m, *, grid=None):
    """(G, T) da onda por rota; no grid 608 preserva literalmente o plano medido no gfx942.

    G divide 40 (cada metade gate/up). Em grids menores só aumentamos G quando
    necessário para as tarefas gate/up não ultrapassarem as CTAs disponíveis.
    """
    if grid is None:
        from runtime.alvo_gpu import resolver_alvo
        grid = resolver_alvo().grid_programa
    if type(grid) is not int or grid <= 0:
        raise ValueError('Grid operacional MoE deve ser inteiro positivo')
    g = {2: 4, 4: 8, 7: 10}.get(m, grupo_padrao(m))
    if grid < 608 and m <= 8:
        g = next((c for c in GRUPOS_VALIDOS if c >= g and 10 * m * (80 // c) <= grid), None)
        if g is None:
            raise ValueError('Grid MoE insuficiente para uma onda gate/up')
    return g, 2


def plano_reuso_608(m, variante=None, *, grid=None):
    """Plano do reuso por slots; o maior nível (GU ou DN) cabe no grid operacional.

    No gfx942/608, Q é o original. Um Q explícito acima do grid é limitado ao
    máximo admitido, mantendo a cobertura q, q+Q, ... de todos os blocos.
    """
    import re
    if m not in (4, 8):
        raise ValueError('MoE reuso (PROF-MOE-2) só nas formas M4 e M8 cobertas pelo A/B')
    from runtime.recorte_grid import recorte_do_alvo
    rc = recorte_do_alvo()
    if variante is None and rc is not None:  # PORTE-395: slots e tiles pelo recorte do grid do programa
        return plano_reuso_recorte(m, rc['moe_reuso'], grid=grid)
    if variante is None:
        q, gu, dn = (24, 4, 8) if m == 4 else (48, 8, 16)
    else:
        x = re.fullmatch(r'q(\d+)gu(4|8)dn(4|8|16)', variante) if type(variante) is str else None
        if x is None:
            raise ValueError('Variante reuso inválida: %r' % (variante,))
        q, gu, dn = map(int, x.groups())
    if not 1 <= q <= 10 * m:
        raise ValueError('Slots reuso fora de 1..R: %r' % (variante,))
    if grid is None:
        from runtime.alvo_gpu import resolver_alvo
        grid = resolver_alvo().grid_programa
    if type(grid) is not int or grid <= 0:
        raise ValueError('Grid operacional MoE deve ser inteiro positivo')
    if grid < 608:
        q = min(q, grid // max(80 // gu, 160 // dn))
        if not q:
            raise ValueError('Grid MoE insuficiente para reuso gate/up e down')
    return dict(RB=4 if m == 4 else 8, Q=q, GU=gu, DN=dn, FC=64)


def plano_reuso_recorte(m, cfg, *, grid=None):
    """Plano reuso (por expert distinto) com gate/up e down em ondas x grid tarefas (PORTE-395, recorte pelo grid).

    @param m: tokens da camada (4 ou 8)
    @param cfg: entrada 'moe_reuso' da tabela de recorte: {'ondas', 'slots': {M: Q}, 'FC'}
    @param grid: grid persistente (None = AlvoGpu.grid_programa do alvo resolvido)
    @return: dict RB/Q/GU/DN/FC no formato de plano_reuso_608
    @throws ValueError: Q, grid e ondas sem GU/DN válidos para o corpo reuso
    @llmdoc GU = Q x 80 / (ondas x grid) tiles do W13 por tarefa e DN = Q x 160 / (ondas x grid) tiles do W2: gate/up
        e down saem com exatamente ondas x grid tarefas; cada expert distinto é lido uma vez (o slot q faz os blocos
        q, q + Q, ...). As restrições de divisibilidade são as de _emitir_reuso.
    """
    from runtime.recorte_grid import grid_do_recorte, tarefas_por_onda
    grid = grid_do_recorte() if grid is None else grid
    n = tarefas_por_onda(grid, cfg['ondas'])
    q = cfg['slots'][m]
    rb = 4 if m == 4 else 8
    if (q * 80) % n or (q * 160) % n:
        raise ValueError('Reuso recortado: Q=%d sem GU/DN inteiros para %d tarefas' % (q, n))
    gu, dn = q * 80 // n, q * 160 // n
    nj = MOE['H'] // 16 // dn
    if (2 * MOE['I'] // 16 % gu or gu % 4 or (MOE['I'] // 16) % gu or MOE['H'] // 16 % dn or dn % 4
            or (rb * 5) % nj or (16 * dn) % cfg['FC'] or not 1 <= q <= 10 * m):
        raise ValueError('Reuso recortado inconsistente com o corpo: Q=%d GU=%d DN=%d' % (q, gu, dn))
    return dict(RB=rb, Q=q, GU=gu, DN=dn, FC=cfg['FC'])


def variante_reuso_valida(v):
    import re
    return v is True or (type(v) is str and re.fullmatch(r'q(\d+)gu(4|8)dn(4|8|16)', v) is not None)


def blocos_gate_up(p):
    """(j0, tiles) das tarefas gate/up de uma rota no caminho por rota: G tiles (G | 40, um lado só) ou, com ONDA12,
    12 tiles alinhados no W13 inteiro (0,12,...,60 e a última de 8; a de j0=36 atravessa gate|up)."""
    G, n = p['G'], 2 * p['I'] // 16
    if (p.get('R78') or {}).get('ONDA12'):
        return [(j0, min(12, n - j0)) for j0 in range(0, n, 12)]
    if (p.get('R78') or {}).get('ONDA16'):  # DEF-MOE: 16 tiles no W13 inteiro (a j0=32 atravessa gate|up)
        return [(j0, 16) for j0 in range(0, n, 16)]
    if (p.get('R78') or {}).get('G6'):  # LADRILHO: 6 tiles alinhadas no W13 inteiro (a última de 2)
        return [(j0, min(6, n - j0)) for j0 in range(0, n, 6)]
    return [(j0, G) for j0 in range(0, n, G)]


def _ondas_gate_up_512(p, grid):
    """Partição lógica por linhas, sem prometer residência simultânea nem barreira GPU.

    Cada tarefa independente por (linha, rota, tile) termina antes de a CTA buscar
    outra tarefa. Ativar depende das escritas gate/up da própria rota; não é uma
    barreira que mantenha as 560 CTAs residentes. A ordem física é do scheduler.
    """
    m = p['M']
    por_linha = p['TOPK'] * len(blocos_gate_up(p))
    total = m * por_linha
    if grid != 512 or total != 560 or m not in (4, 8):
        raise ValueError('G6/ONDA12 em duas passadas exige gfx950/grid512 e 560 tarefas por rota')
    metade = m // 2
    partes = [{'linhas': [inicio, inicio + metade], 'tarefas': metade * por_linha}
              for inicio in range(0, m, metade)]
    if any(parte['tarefas'] > grid for parte in partes) or sum(x['tarefas'] for x in partes) != total:
        raise ValueError('Partição gate/up excede grid ou perde tarefas')
    return dict(grid=grid, tarefas=total, limite_uma_onda=grid,
                excedente_minimo=total - grid, passadas_minimas=2, partes_logicas=partes,
                barreira_entre_partes=False, residencia_simultanea_560=False,
                ordem_fisica_pendente=True)


def plano_moe_u5(*, tokens, tiles_por_tarefa=None, r78=False, agrupado=False, fusoes=False, m4=False, onda=False,
                 onda12=False, reuso=False, conferencia=False, equilibrio=False, grid=None, arquitetura=None,
                 draft=False):
    """r78 (opt-in, core --moe-u5-r78): pacote A — projeções/shared numa tile 16 com as duas waves, combinar
    routed por faixas de 256 colunas e combinação final por faixas de 512 (PARTES=2); agrupado (exige r78, M>=4):
    pacote B — rotas do mesmo expert numa tarefa (CORPOS 51..55). Ausentes = lista/SHA de antes.
    onda (PROF-MOE, exige m4): G do gate/up e T do down+combinar do caminho por rota (M<=8) dimensionados para o
    grid 608 (plano_onda_608); só a lista muda (o core é o mesmo). onda12 (exige onda; core --p3-moe-onda): no M8,
    gate/up em tarefas de 12 tiles (blocos_gate_up), 560 tarefas. Em gfx950/grid512 não cabe numa única onda:
    opt-in por rota usa a fila finita em pelo menos duas passadas, sem residência simultânea prometida.
    reuso (PROF-MOE-2, exige onda e fusoes; core --p3-moe-reuso): no M4/M8, routed por blocos de rotas do mesmo
    expert (plano_reuso_608). conferencia (PROF-MOE-2, exige fusoes; core --p3-moe-reuso, D-P3-1): a conferência das
    escalas W13/W2 dos experts escolhidos sai do rotear+quant (8 acessos) para uma tarefa irmã por linha (CORPO 59).
    draft (F1-1(a) MI300-R15): a camada MoE do modelo draft fica sempre no caminho por rota, também no M>=12 em que o
    target usa o agrupado (FIRST M16 do B4: d4f 0,938 contra 0,965 ms, as saídas comuns com os mesmos bits).

    @param draft: True = plano da camada MoE do draft (ignora o agrupado); False = target
    @return: dict do plano U5 da camada
    @throws ValueError: forma ou combinação de opções fora do contrato
    @llmdoc Os chamadores com modelo (ProdutorBlocoMoE do serving, prova_grupo_draft, produtor_draft do R33) passam
        draft=True no draft: o mesmo plano no harness e no serving."""
    from runtime.recorte_grid import m_maximo
    if type(tokens) is not int or not 1 <= tokens <= m_maximo():  # PORTE-395: gfx1151 até 64 (prefill em bloco)
        raise ValueError('MoE U5 admite M1-32 (decode B1-8 x T1/T4); gfx1151 até 64')
    g = grupo_padrao(tokens) if tiles_por_tarefa is None else tiles_por_tarefa
    if type(g) is not int or g not in GRUPOS_VALIDOS:
        raise ValueError('Tiles por tarefa MoE U5 devem dividir 40: ' + str(GRUPOS_VALIDOS))
    variante = None
    if type(reuso) is str:  # variante do plano reuso (A/B da lista): 'q<Q>gu<GU>dn<DN>'
        variante, reuso = reuso, True
        if not variante_reuso_valida(variante):
            raise ValueError('Variante reuso inválida: %r' % (variante,))
    if type(equilibrio) is not bool or (equilibrio and not onda):
        raise ValueError('MoE equilibrio (PROF-MOE-2) exige onda (bool literal)')
    if (any(type(x) is not bool for x in (r78, agrupado, fusoes, m4, onda, onda12, reuso, conferencia, draft))
            or (agrupado and not r78) or (fusoes and not r78) or (m4 and not r78)
            or (onda and (not m4 or tiles_por_tarefa is not None)) or (onda12 and not onda)
            or (reuso and not (onda and fusoes)) or (conferencia and not fusoes)):
        raise ValueError('MoE R78: r78/agrupado/fusoes/m4/onda/reuso/conferencia/draft bool literais; agrupado, fusoes e m4 '
                         'exigem r78; onda exige m4 e G automático; reuso exige onda e fusoes; conferencia exige fusoes')
    if grid is not None and (type(grid) is not int or grid <= 0):
        raise ValueError('Grid operacional MoE deve ser inteiro positivo')
    p = dict(M=tokens, G=g, **MOE)
    if r78:
        p['R78'] = dict(FAIXA_COMBINAR=256, FAIXA_SHARED=512)
        # M4 (Astra 16): down dos dez experts + combinar numa tarefa por (linha, 32 colunas) no caminho por rota;
        # com M4 o agrupado fica para M>=12 (no B1-B2 o agrupado quase não reusa pesos: 1,7 rota por expert).
        # O draft fica por rota em todo M (F1-1(a) MI300-R15).
        if agrupado and not draft and tokens >= (12 if m4 else 4):
            p['R78']['AGRUPADO'] = plano_agrupado_r78(tokens)
            from runtime.alvo_gpu import resolver_alvo
            alvo = resolver_alvo(arquitetura)
            if alvo.gfx == 'gfx950':  # grid512: 560 tarefas do M16 não cabem numa onda (X17)
                p['R78']['AGRUPADO'] = agrupado_no_grid(p['R78']['AGRUPADO'],
                                                        alvo.grid_padrao if grid is None else grid)
            elif alvo.gfx == 'gfx1151':  # PORTE-395: gate/up e down numa onda do grid do programa (80)
                p['R78']['AGRUPADO'] = agrupado_no_grid(p['R78']['AGRUPADO'],
                                                        alvo.grid_programa if grid is None else grid)
            # As fusões ligam junto com o core de produção do alvo (registro runtime/cores_producao.json). L25
            # (gfx942): o mesmo plano com o Q literal do grid 608 (Q = 56; M16: R = 160, ceil(160/56) = 3 blocos por slot).
            from runtime.alvo_gpu import registro_core
            nucleo = registro_core(alvo.gfx, 'core')
            # MOE-FUSAO F1 (core moe_agrupar_fundido): a tabela de blocos montada em cada gate/up (CORPO 52,
            # ENTRADA_ISOLADA 1), sem a tarefa de agrupar; limites da LDS do corpo: R <= 160 e no máximo 16 blocos por
            # slot. Mesmos inteiros da tabela e a mesma GEMM: bits iguais.
            ag = p['R78']['AGRUPADO']
            if (nucleo.get('moe_agrupar_fundido') and 10 * tokens <= AGRUPAR_FUNDIDO_RMAX
                    and -(-10 * tokens // ag['Q']) <= AGRUPAR_FUNDIDO_SLOTS):
                ag = p['R78']['AGRUPADO'] = dict(ag, AGRUPAR_FUNDIDO=True)
                # MOE-FUSAO F2 (core moe_ativar_fundido): SiLU*up + quant inter no prólogo de cada down (CORPO 54,
                # ENTRADA_ISOLADA 1), sem a tarefa de ativar; A do bloco na LDS (RB <= 8) e faixas jg inteiras.
                nj = MOE['H'] // 16 // ag['DN']
                if (nucleo.get('moe_ativar_fundido') and ag['RB'] <= 8 and not (ag['RB'] * MOE['I']) % nj
                        and not (ag['RB'] * 5) % nj):
                    ag = p['R78']['AGRUPADO'] = dict(ag, ATIVAR_FUNDIDO=True)
                    # MOE-SLOTS (core moe_transbordo): os blocos b >= Q em unidades de GO tiles (gate/up 4, down
                    # 8) espalhadas pelas tarefas (unidade k -> tarefa k mod T), em vez de um 2º bloco inteiro no slot
                    # b mod Q. Cada tile com a mesma cadeia K: bits iguais.
                    if nucleo.get('moe_transbordo'):
                        p['R78']['AGRUPADO'] = dict(ag, TRANSBORDO=dict(GU=TRANSBORDO_GO_GU, DN=TRANSBORDO_GO_DN))
        elif m4:
            p['R78']['M4'] = dict(T=2)
            if onda and tokens <= 8:  # PROF-MOE: dimensiona o gate/up por grid; G/T não mudam no gfx942
                if grid is None:
                    from runtime.alvo_gpu import resolver_alvo
                    grid = resolver_alvo().grid_programa
                p['G'], p['R78']['M4']['T'] = plano_onda_608(tokens, grid=grid)
                p['R78']['ONDA'] = True
                if onda12 and tokens == 8:
                    # 12 tiles é o máximo aceito no HOST/device; 560 tarefas não cabem
                    # simultaneamente no grid512. No gfx950 explícito, são duas
                    # passadas da fila finita, sem trocar para os corpos REUSO CK.
                    if grid < 560:
                        from runtime.alvo_gpu import resolver_alvo
                        alvo = resolver_alvo(arquitetura)
                        if grid != alvo.grid_padrao or alvo.gfx != 'gfx950' or reuso:
                            raise ValueError('ONDA12 exige grid>=560 ou gfx950/grid512 por rota em duas passadas')
                    if grid == 512:
                        # DEF-MOE (A): no grid512 o ONDA12 (560 tarefas) ocupa duas ondas; ficam tarefas de 16
                        # tiles alinhadas no W13 inteiro (5 por rota, 400 tarefas, uma onda; a j0=32 atravessa
                        # gate|up como a j0=36 do ONDA12). Mesmo corpo p3_gate_up, mesma cadeia K por tile e as
                        # mesmas tiles por wave (j, j+2; j0 % 4 == 0): bits iguais.
                        p['R78']['ONDA16'] = True
                        p['R78']['GATE_UP_UMA_ONDA_512'] = dict(G=16, tarefas=10 * tokens * 5)
                    else:
                        p['R78']['ONDA12'] = True
                if _MOE_G6.get() and tokens == 4:
                    if grid < 560:
                        from runtime.alvo_gpu import resolver_alvo
                        alvo = resolver_alvo(arquitetura)
                        if grid != alvo.grid_padrao or alvo.gfx != 'gfx950' or reuso:
                            raise ValueError('Ladrilho MoE G6 excede uma onda do grid; duas passadas exigem gfx950/grid512 por rota')
                    p['R78']['G6'] = True
                    if grid == 512:
                        p['R78']['ONDAS_GATE_UP_512'] = _ondas_gate_up_512(p, grid)
                if equilibrio and tokens == 8:  # PROF-MOE-2: down+combinar do M8 com 64 colunas (320 tarefas)
                    p['R78']['M4']['T'] = 4
                if reuso and tokens in (4, 8):  # PROF-MOE-2: blocos de rotas do mesmo expert (M4/M8)
                    p['R78']['REUSO'] = plano_reuso_608(tokens, variante, grid=grid)
        if fusoes:  # Astra 16: M5 (rotear + quant A por linha) e M2 (combinar routed + combinação final)
            p['R78']['FUSOES'] = True
        if conferencia:  # PROF-MOE-2 (D-P3-1): conferência das escalas numa tarefa irmã por linha
            p['R78']['CONFERENCIA'] = True
    return p


# INTEG17 (MOE-ATIVAR-B2 só no kernel da classe de forma 8, D-MI350-9): no M8/ONDA16 do gfx950 (grid512) o gate/up
# PAREADO (tarefa k = as 8 tiles de gate e as 8 de up do grupo k de 128 canais, 10 acessos) faz o SiLU*up + quant FP8 do
# grupo no epílogo, sem a tarefa de ativar (CORPO 44). Só o core classe8 tem esse corpo (MK_CLASSE_FORMA == 8 em
# native/gfx950/moe_composto_device.h); o de todas as formas recusa a tarefa pareada. Então a emissão pareada vale só para a
# forma (modelo, M) que o perfil de produção põe na classe 8 (runtime/perfil_producao_mi300.CORE_POR_FORMA: o target
# M8, t2c0/B2; INTEG18: também o draft M8, d2f/d2m); quem emite sem modelo (MoE isolado, codegen) e as formas fora da
# classe 8 ficam no plano de antes, byte a byte.
GATE_UP_PAR_CLASSE = 8


def gate_up_par_forma(p, modelo):
    """True se a camada MoE do plano `p`, emitida para `modelo` ('target'/'draft'; None = sem forma), usa o gate/up
    pareado: M8/ONDA16 (só gfx950/grid512) e a forma (modelo, M) no kernel da classe 8 (CORE_POR_FORMA)."""
    if modelo is None or not (p.get('R78') or {}).get('ONDA16'):
        return False
    if modelo not in ('target', 'draft'):
        raise ValueError('MOE-ATIVAR-B2: modelo da camada MoE exige target/draft: %r' % (modelo,))
    from runtime.perfil_producao_mi300 import classe_forma
    return classe_forma('gfx950', modelo, p['M']) == GATE_UP_PAR_CLASSE


def tarefas_moe_por_camada(p, modelo=None):
    """Contagem estática por camada MoE (sem FIM); `modelo` = o da emissão (gate_up_par_forma)."""
    M, G, b16 = p['M'], p['G'], (p['M'] + 15) // 16
    r = {'PROJECOES': 17 * b16, 'ROTEAR': M, 'QUANT_A': M, 'GATE_UP': M * 10 * len(blocos_gate_up(p)),
         'ATIVAR': M * 10, 'DOWN': M * 10 * (160 // G), 'COMBINAR': M, 'SHARED_GATE_UP': 20 * b16,
         'SHARED_ATIVAR': M, 'SHARED_DOWN': 80 * b16, 'SHARED_COMBINAR': M}
    r78 = p.get('R78')
    if r78:
        r.update(PROJECOES=33 * b16, SHARED_GATE_UP=80 * b16, SHARED_DOWN=160 * b16,
                 COMBINAR=M * 2560 // r78['FAIXA_COMBINAR'], SHARED_COMBINAR=M * 2560 // r78['FAIXA_SHARED'])
        ag = r78.get('AGRUPADO')
        if ag:
            R = 10 * M
            # MOE-FUSAO F1/F2: o agrupar vai no gate/up (AGRUPAR_FUNDIDO) e o ativar no prólogo do down (ATIVAR_FUNDIDO).
            r.update(AGRUPAR=0 if ag.get('AGRUPAR_FUNDIDO') else 1, GATE_UP=ag['Q'] * 80 // ag['GU'],
                     ATIVAR=0 if ag.get('ATIVAR_FUNDIDO') else ag['Q'], DOWN=ag['Q'] * 160 // ag['DN'],
                     COMBINAR=2560 // ag['FC'])
        if r78.get('FUSOES'):
            r.update(QUANT_A=0, SHARED_COMBINAR=0)
        if r78.get('M4'):
            r.update(DOWN=0, COMBINAR=0, DOWN_COMBINAR=M * 160 // r78['M4']['T'])
        if gate_up_par_forma(p, modelo):  # MOE-ATIVAR-B2 (classe 8): o ativar vai no epílogo do gate/up pareado
            r.update(ATIVAR=0)
        ru = r78.get('REUSO')
        if ru:
            R = 10 * M
            r.update(GATE_UP=ru['Q'] * 80 // ru['GU'], ATIVAR=0, DOWN=ru['Q'] * 160 // ru['DN'], COMBINAR=2560 // ru['FC'],
                     DOWN_COMBINAR=0)
        if r78.get('CONFERENCIA'):
            r['CONFERIR'] = M
        if r78.get('FUSOES') and rotear_partes_efetivas(M):
            r['ROTEAR'] = M * rotear_partes_efetivas(M)  # ROTEAR-PARTES (só M8)
    r['total'] = sum(r.values())
    return r


def emitir_camada_moe(c, prefixo, mixed, saida, p, modelo=None):
    """Emite uma camada MoE no construtor do caller; devolve ids/buffers. `modelo` ('target'/'draft') = a forma da
    camada, que decide o gate/up pareado do kernel da classe 8 (gate_up_par_forma); None = plano sem forma (de antes).

    @param c: construtor do grafo
    @param prefixo: alias da camada
    @param mixed: hidden normalizado BF16 [M][2560]
    @param saida: saída do bloco [M][2560] (BF16 no MI300; F32 nas formas W4A16/W8A16 do gfx1151)
    @param p: plano (plano_moe_u5, plano_moe_w4a16_395 ou plano_moe_w8a16_395)
    @param modelo: 'target' | 'draft' | None
    @return: dict com ids e buffers da camada
    @throws ValueError: fronteira fora do contrato do plano
    @llmdoc PORTE-395: os planos W4A16 (§9.moe) e W8A16 (§9.moe-w8, experts do MTP) vão para
        _emitir_camada_moe_w4a16_395; os demais planos seguem o U5 FP8 de antes, sem mudança.
    """
    if p.get('forma') in (FORMA_MOE_W4A16_395, FORMA_MOE_W8A16_395):
        return _emitir_camada_moe_w4a16_395(c, prefixo, mixed, saida, p)
    from grafo.descritores import Acesso, Modo, Opcode
    M, G, H, I, E, K, NP = p['M'], p['G'], p['H'], p['I'], p['E'], p['TOPK'], p['NPROJ']
    if (mixed.forma != (M, H) or saida.forma != (M, H) or mixed.dtype != 'bf16' or saida.dtype != 'bf16'
            or saida.categoria in ('peso', 'entrada')):
        raise ValueError('Fronteira MoE U5 exige mixed/saída M x 2560 BF16')
    b = lambda nome, forma, dtype, cat='temporario', res='direta': c.buffer(prefixo + '.' + nome, forma, dtype, cat, res)
    w_proj = b('gate.weight', (NP, H), 'bf16', 'peso')
    w13 = b('experts.w13_weight', (E, 2 * I, H), 'fp8', 'peso', 'expert_slot')
    s13 = b('experts.w13_weight_scale', (E,) + p['SW13'], 'f32', 'peso', 'expert_slot')
    w2 = b('experts.w2_weight', (E, H, I), 'fp8', 'peso', 'expert_slot')
    s2 = b('experts.w2_weight_scale', (E,) + p['SW2'], 'f32', 'peso', 'expert_slot')
    w_sgu = b('shared_expert.gate_up_proj.weight', (2 * I, H), 'bf16', 'peso')
    w_sdown = b('shared_expert.down_proj.weight', (H, I), 'bf16', 'peso')
    scratch = b('projecoes.scratch', (M, NP), 'f32')
    logits = b('router.logits', (M, E), 'f32')
    logit_shared = b('router.logit_shared', (M,), 'bf16')
    ids = b('router.ids', (M, K), 'i64')
    pesos = b('router.pesos', (M, K), 'f32')
    a8, sa = b('routed.a', (M, H), 'fp8'), b('routed.sa', (M, H // 128), 'f32')
    gate = up = ativ = inter = si = down = None  # R78 agrupado: buffers por bloco em _emitir_r78
    if not ((p.get('R78') or {}).get('AGRUPADO') or (p.get('R78') or {}).get('REUSO')):
        gate, up = b('routed.gate', (M, K, I), 'f32'), b('routed.up', (M, K, I), 'f32')
        ativ, inter = b('routed.ativacao', (M, K, I), 'bf16'), b('routed.inter', (M, K, I), 'fp8')
        si, down = b('routed.si', (M, K, I // 128), 'f32'), b('routed.down', (M, K, H), 'f32')
    y_f32, y_bf16 = b('routed.y_f32', (M, H), 'f32'), b('routed.y_bf16', (M, H), 'bf16')
    sgate, sup = b('shared.gate', (M, I), 'f32'), b('shared.up', (M, I), 'f32')
    sativ, sdown = b('shared.ativacao', (M, I), 'bf16'), b('shared.down', (M, H), 'f32')
    A, L, W = Acesso, Modo.LER, Modo.GRAVAR
    t0 = len(c.tarefas)
    if p.get('R78'):
        return _emitir_r78(c, prefixo, mixed, saida, p, b, t0, w_proj, w13, s13, w2, s2, w_sgu, w_sdown, scratch,
                           logits, logit_shared, ids, pesos, a8, sa, y_f32, y_bf16, sgate, sup, sativ, sdown,
                           (gate, up, ativ, inter, si, down), gate_up_par=gate_up_par_forma(p, modelo))
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for col in range(0, NP, 32):
            q = min(32, NP - col)
            c.tarefa('%s.projecoes.tile.%d.%d' % (prefixo, bm, col // 32), Opcode.GEMM, cabeca=bm, inicio=col,
                     quantidade=q, acessos=(A(mixed.id, L, r0 * H, rows * H), A(w_proj.id, L, 0, NP * H, 2 * 16 * H))
                     + tuple(A(scratch.id, W, (r0 + r) * NP + col, q) for r in range(rows)),
                     parametros={'M': M, 'N': NP, 'K': H, 'CORPO': CORPO_MOE_PROJECOES})
    for r in range(M):
        c.tarefa('%s.rotear.r%d' % (prefixo, r), Opcode.MOE_ROTEAR, requisicao=r,
                 acessos=(A(scratch.id, L, r * NP, NP), A(logits.id, W, r * E, E), A(logit_shared.id, W, r, 1),
                          A(ids.id, W, r * K, K), A(pesos.id, W, r * K, K)),
                 parametros={'M': M, 'EXPERTS': E, 'TOPK': K, 'CORPO': CORPO_MOE_ROTEAR})
    for r in range(M):
        c.tarefa('%s.quant_a.r%d' % (prefixo, r), Opcode.COPIAR, requisicao=r, quantidade=H,
                 acessos=(A(mixed.id, L, r * H, H), A(a8.id, W, r * H, H), A(sa.id, W, r * 20, 20),
                          A(ids.id, L, r * K, K), A(pesos.id, L, r * K, K),
                          A(s13.id, L, 0, s13.elementos, K * 200), A(s2.id, L, 0, s2.elementos, K * 100)),
                 parametros={'M': M, 'CORPO': CORPO_MOE_QUANT_A})
    for r in range(M):
        for s in range(K):
            rota = r * K + s
            for j0 in range(0, 2 * I // 16, G):
                destino, col = (gate, j0 * 16) if j0 < I // 16 else (up, (j0 - I // 16) * 16)
                c.tarefa('%s.gate_up.r%d.s%d.t%d' % (prefixo, r, s, j0), Opcode.GEMM, requisicao=r, cabeca=s,
                         inicio=j0 * 16, quantidade=16 * G,
                         acessos=(A(a8.id, L, r * H, H), A(sa.id, L, r * 20, 20), A(ids.id, L, rota, 1),
                                  A(w13.id, L, 0, w13.elementos, 16 * G * H), A(s13.id, L, 0, s13.elementos, 100),
                                  A(destino.id, W, rota * I + col, 16 * G)),
                         parametros={'M': M, 'N': I, 'K': H, 'TOPK': K, 'FP8': 1, 'TAMANHO': G,
                                     'CORPO': CORPO_MOE_GATE_UP})
            c.tarefa('%s.ativar.r%d.s%d' % (prefixo, r, s), Opcode.MLP_ATIVAR, requisicao=r, cabeca=s, quantidade=I,
                     acessos=(A(gate.id, L, rota * I, I), A(up.id, L, rota * I, I), A(ativ.id, W, rota * I, I),
                              A(inter.id, W, rota * I, I), A(si.id, W, rota * 5, 5)),
                     parametros={'M': M, 'CORPO': CORPO_MOE_ATIVAR})
            for j0 in range(0, H // 16, G):
                c.tarefa('%s.down.r%d.s%d.t%d' % (prefixo, r, s, j0), Opcode.GEMM, requisicao=r, cabeca=s,
                         inicio=j0 * 16, quantidade=16 * G,
                         acessos=(A(inter.id, L, rota * I, I), A(si.id, L, rota * 5, 5), A(ids.id, L, rota, 1),
                                  A(w2.id, L, 0, w2.elementos, 16 * G * I), A(s2.id, L, 0, s2.elementos, 100),
                                  A(down.id, W, rota * H + j0 * 16, 16 * G)),
                         parametros={'M': M, 'N': H, 'K': I, 'TOPK': K, 'FP8': 1, 'TAMANHO': G,
                                     'CORPO': CORPO_MOE_DOWN})
        c.tarefa('%s.combinar.r%d' % (prefixo, r), Opcode.MOE_REDUZIR, requisicao=r, quantidade=H,
                 acessos=(A(ids.id, L, r * K, K), A(pesos.id, L, r * K, K), A(down.id, L, r * K * H, K * H),
                          A(y_f32.id, W, r * H, H), A(y_bf16.id, W, r * H, H)),
                 parametros={'M': M, 'TOPK': K, 'ORDEM_EXPERT_CRESCENTE': 1, 'CORPO': CORPO_MOE_COMBINAR})
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for col in range(0, I, 32):
            out = []
            for r in range(rows):
                out += [A(sgate.id, W, (r0 + r) * I + col, 32), A(sup.id, W, (r0 + r) * I + col, 32)]
            c.tarefa('%s.shared.gate_up.tile.%d.%d' % (prefixo, bm, col // 32), Opcode.GEMM, cabeca=bm, inicio=col,
                     quantidade=32, acessos=(A(mixed.id, L, r0 * H, rows * H), A(w_sgu.id, L, 0, 2 * I * H, 2 * 32 * H))
                     + tuple(out), parametros={'M': M, 'N': I, 'K': H, 'CORPO': CORPO_MOE_SHARED_GATE_UP})
    for r in range(M):
        c.tarefa('%s.shared.ativar.r%d' % (prefixo, r), Opcode.MLP_ATIVAR, requisicao=r, quantidade=I,
                 acessos=(A(sgate.id, L, r * I, I), A(sup.id, L, r * I, I), A(sativ.id, W, r * I, I)),
                 parametros={'M': M, 'CORPO': CORPO_MOE_SHARED_ATIVAR})
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for col in range(0, H, 32):
            c.tarefa('%s.shared.down.tile.%d.%d' % (prefixo, bm, col // 32), Opcode.GEMM, cabeca=bm, inicio=col,
                     quantidade=32, acessos=(A(sativ.id, L, r0 * I, rows * I), A(w_sdown.id, L, 0, H * I, 32 * I))
                     + tuple(A(sdown.id, W, (r0 + r) * H + col, 32) for r in range(rows)),
                     parametros={'M': M, 'N': H, 'K': I, 'CORPO': CORPO_MOE_SHARED_DOWN})
    for r in range(M):
        c.tarefa('%s.shared.combinar.r%d' % (prefixo, r), Opcode.MOE_REDUZIR, requisicao=r, quantidade=H,
                 acessos=(A(sdown.id, L, r * H, H), A(logit_shared.id, L, r, 1), A(y_bf16.id, L, r * H, H),
                          A(saida.id, W, r * H, H)),
                 parametros={'M': M, 'CORPO': CORPO_MOE_SHARED_COMBINAR})
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'bancos': [w13.id, s13.id, w2.id, s2.id]}


def _emitir_r78(c, prefixo, mixed, saida, p, b, t0, w_proj, w13, s13, w2, s2, w_sgu, w_sdown, scratch,
                logits, logit_shared, ids, pesos, a8, sa, y_f32, y_bf16, sgate, sup, sativ, sdown, por_rota,
                gate_up_par=False):
    """R78 (core --moe-u5-r78): mesmos buffers/fronteiras; tarefas com PARTES=2 (uma tile/faixa nas duas waves) e,
    com AGRUPADO, o routed por blocos de rotas do mesmo expert (CORPOS 51..55). O shared expert é emitido logo
    depois das projeções (só lê `mixed`): começa junto do router, sem esperar o routed."""
    from grafo.abi import (CORPO_MOE_AGRUPAR, CORPO_MOE_ATIVAR_AGRUPADO, CORPO_MOE_COMBINAR_AGRUPADO,
                           CORPO_MOE_CONFERIR_ESCALAS, CORPO_MOE_DOWN_AGRUPADO, CORPO_MOE_DOWN_COMBINAR,
                           CORPO_MOE_DOWN_REUSO, CORPO_MOE_GATE_UP_AGRUPADO, CORPO_MOE_GATE_UP_REUSO)
    from grafo.descritores import Acesso as A, Modo, Opcode
    L, W = Modo.LER, Modo.GRAVAR
    M, G, H, I, E, K, NP = p['M'], p['G'], p['H'], p['I'], p['E'], p['TOPK'], p['NPROJ']
    r78 = p['R78']
    ag = r78.get('AGRUPADO')
    FC, FS, P2 = r78['FAIXA_COMBINAR'], r78['FAIXA_SHARED'], {'PARTES': 2}
    fus = bool(r78.get('FUSOES'))
    ru = r78.get('REUSO')
    conf = bool(r78.get('CONFERENCIA'))
    m4 = r78.get('M4') is not None
    T4 = r78['M4']['T'] if m4 else 0
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for col in range(0, NP, 16):
            q = min(16, NP - col)
            c.tarefa('%s.projecoes.tile.%d.%d' % (prefixo, bm, col // 16), Opcode.GEMM, cabeca=bm, inicio=col,
                     quantidade=q, acessos=(A(mixed.id, L, r0 * H, rows * H), A(w_proj.id, L, 0, NP * H, 16 * H))
                     + tuple(A(scratch.id, W, (r0 + r) * NP + col, q) for r in range(rows)),
                     parametros={'M': M, 'N': NP, 'K': H, 'CORPO': CORPO_MOE_PROJECOES, **P2})
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for meia, destino in ((0, sgate), (1, sup)):
            for col in range(0, I, 16):
                c.tarefa('%s.shared.%s.tile.%d.%d' % (prefixo, ('gate', 'up')[meia], bm, col // 16), Opcode.GEMM,
                         cabeca=bm, inicio=col, quantidade=16,
                         acessos=(A(mixed.id, L, r0 * H, rows * H), A(w_sgu.id, L, meia * I * H, I * H, 16 * H))
                         + tuple(A(destino.id, W, (r0 + r) * I + col, 16) for r in range(rows)),
                         parametros={'M': M, 'N': I, 'K': H, 'CORPO': CORPO_MOE_SHARED_GATE_UP, **P2})
    rot = []  # P5-ESPERA-LEQUE: id do rotear(_quant) por linha
    rpartes = rotear_partes_efetivas(M) if fus else 0  # B2-PACOTE: só M8
    if rpartes and not conf:
        raise ValueError('ROTEAR-PARTES exige a conferência no CORPO 59 (--cadeia-moe-conferencia)')
    fx = faixas_rotear_partes(rpartes) if rpartes else [(0, 20)]
    for r in range(M if fus else 0):  # M5: rotear + quant A da linha numa tarefa (CORPO 41, PARTES=2)
        # PROF-MOE-2 (conferencia): sem os bancos de escala (8 acessos); a conferência vai para o CORPO 59.
        q0 = (fx[0][1] - fx[0][0]) * 128
        rot.append(c.tarefa('%s.rotear_quant.r%d' % (prefixo, r), Opcode.MOE_ROTEAR, requisicao=r, quantidade=q0,
                 acessos=(A(scratch.id, L, r * NP, NP), A(logits.id, W, r * E, E), A(logit_shared.id, W, r, 1),
                          A(ids.id, W, r * K, K), A(pesos.id, W, r * K, K), A(mixed.id, L, r * H, q0),
                          A(a8.id, W, r * H, q0), A(sa.id, W, r * 20, q0 // 128))
                 + (() if conf else (A(s13.id, L, 0, s13.elementos, K * 200), A(s2.id, L, 0, s2.elementos, K * 100))),
                 parametros={'M': M, 'EXPERTS': E, 'TOPK': K, 'CORPO': CORPO_MOE_ROTEAR, **P2}).id)
        for j, (g0, g1) in enumerate(fx[1:], 1):  # ROTEAR-PARTES: só a quant A da faixa
            i0, q = g0 * 128, (g1 - g0) * 128
            c.tarefa('%s.rotear_quant.r%d.p%d' % (prefixo, r, j), Opcode.MOE_ROTEAR, requisicao=r, inicio=i0, quantidade=q,
                     acessos=(A(mixed.id, L, r * H + i0, q), A(a8.id, W, r * H + i0, q), A(sa.id, W, r * 20 + g0, g1 - g0)),
                     parametros={'M': M, 'EXPERTS': E, 'TOPK': K, 'CORPO': CORPO_MOE_ROTEAR, **P2})
    for r in range(0 if fus else M):
        rot.append(c.tarefa('%s.rotear.r%d' % (prefixo, r), Opcode.MOE_ROTEAR, requisicao=r,
                 acessos=(A(scratch.id, L, r * NP, NP), A(logits.id, W, r * E, E), A(logit_shared.id, W, r, 1),
                          A(ids.id, W, r * K, K), A(pesos.id, W, r * K, K)),
                 parametros={'M': M, 'EXPERTS': E, 'TOPK': K, 'CORPO': CORPO_MOE_ROTEAR}).id)
    for r in range(0 if fus else M):
        c.tarefa('%s.quant_a.r%d' % (prefixo, r), Opcode.COPIAR, requisicao=r, quantidade=H,
                 acessos=(A(mixed.id, L, r * H, H), A(a8.id, W, r * H, H), A(sa.id, W, r * 20, 20),
                          A(ids.id, L, r * K, K), A(pesos.id, L, r * K, K),
                          A(s13.id, L, 0, s13.elementos, K * 200), A(s2.id, L, 0, s2.elementos, K * 100)),
                 parametros={'M': M, 'CORPO': CORPO_MOE_QUANT_A})
    apos_rotear = _MOE_SHARED_APOS_ROTEAR.get()  # P5-ESPERA-LEQUE: só a ordem (aresta extra)
    for r in range(M):
        c.tarefa('%s.shared.ativar.r%d' % (prefixo, r), Opcode.MLP_ATIVAR, requisicao=r, quantidade=I,
                 acessos=(A(sgate.id, L, r * I, I), A(sup.id, L, r * I, I), A(sativ.id, W, r * I, I)),
                 dependencias=(rot[r],) if apos_rotear else (),
                 parametros={'M': M, 'CORPO': CORPO_MOE_SHARED_ATIVAR, **P2})
    # PORTE-395: no alvo com recorte (gfx1151) o shared down sai em ondas x grid_programa faixas (80 de 32 colunas, a
    # mesma onda do down roteado); nos CDNA, as 160 tiles de 16 de antes.
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte
    rc = recorte_do_alvo()
    fx_sd = (faixas_recorte(H, grid_do_recorte(), **rc['moe_shared_down']) if rc is not None
             else [(col, 16) for col in range(0, H, 16)])
    for bm in range((M + 15) // 16):
        r0, rows = bm * 16, min(16, M - bm * 16)
        for col, q in fx_sd:
            c.tarefa('%s.shared.down.tile.%d.%d' % (prefixo, bm, col // 16), Opcode.GEMM, cabeca=bm, inicio=col,
                     quantidade=q, acessos=(A(sativ.id, L, r0 * I, rows * I), A(w_sdown.id, L, 0, H * I, q * I))
                     + tuple(A(sdown.id, W, (r0 + r) * H + col, q) for r in range(rows)),
                     parametros={'M': M, 'N': H, 'K': I, 'CORPO': CORPO_MOE_SHARED_DOWN, **P2})
    if ru:
        _emitir_reuso(c, prefixo, p, b, ru, a8, sa, ids, pesos, w13, s13, w2, s2, y_f32, y_bf16, sdown,
                      logit_shared, saida, fus)
    elif ag is None:
        gate, up, ativ, inter, si, down = por_rota
        par = gate_up_par  # MOE-ATIVAR-B2 (classe 8): gate/up pareado com o ativar do grupo no epílogo (sem ativar)
        for r in range(M):
            for s in range(K):
                rota = r * K + s
                for k in range(I // 128 if par else 0):
                    # MOE-ATIVAR-B2 (M8/ONDA16 do gfx950): a tarefa k calcula as 8 tiles de gate e as 8 de up do grupo k
                    # de 128 canais (as mesmas 16 tiles por tarefa e a mesma cadeia K por tile) e faz o SiLU*up + quant
                    # FP8 do grupo no epílogo (a mesma moe_asm_ativar_quant do CORPO 44): bits iguais por construção.
                    c0 = rota * I + 128 * k
                    c.tarefa('%s.gate_up.r%d.s%d.t%d' % (prefixo, r, s, 8 * k), Opcode.GEMM, requisicao=r, cabeca=s,
                             inicio=128 * k, quantidade=256,
                             acessos=(A(a8.id, L, r * H, H), A(sa.id, L, r * 20, 20), A(ids.id, L, rota, 1),
                                      A(w13.id, L, 0, w13.elementos, 16 * 16 * H), A(s13.id, L, 0, s13.elementos, 100),
                                      A(gate.id, W, c0, 128), A(up.id, W, c0, 128), A(ativ.id, W, c0, 128),
                                      A(inter.id, W, c0, 128), A(si.id, W, rota * 5 + k, 1)),
                             parametros={'M': M, 'N': I, 'K': H, 'TOPK': K, 'FP8': 1, 'TAMANHO': 16,
                                         'CORPO': CORPO_MOE_GATE_UP})
                for j0, gq in (() if par else blocos_gate_up(p)):
                    meio = I // 16
                    if j0 < meio < j0 + gq:  # PROF-MOE ONDA12: a tarefa atravessa gate|up (saída nos dois buffers)
                        saidas = (A(gate.id, W, rota * I + j0 * 16, (meio - j0) * 16),
                                  A(up.id, W, rota * I, (j0 + gq - meio) * 16))
                    else:
                        destino, col = (gate, j0 * 16) if j0 < meio else (up, (j0 - meio) * 16)
                        saidas = (A(destino.id, W, rota * I + col, 16 * gq),)
                    c.tarefa('%s.gate_up.r%d.s%d.t%d' % (prefixo, r, s, j0), Opcode.GEMM, requisicao=r, cabeca=s,
                             inicio=j0 * 16, quantidade=16 * gq,
                             acessos=(A(a8.id, L, r * H, H), A(sa.id, L, r * 20, 20), A(ids.id, L, rota, 1),
                                      A(w13.id, L, 0, w13.elementos, 16 * gq * H), A(s13.id, L, 0, s13.elementos, 100))
                             + saidas,
                             parametros={'M': M, 'N': I, 'K': H, 'TOPK': K, 'FP8': 1, 'TAMANHO': gq,
                                         'CORPO': CORPO_MOE_GATE_UP})
                if not par:
                    c.tarefa('%s.ativar.r%d.s%d' % (prefixo, r, s), Opcode.MLP_ATIVAR, requisicao=r, cabeca=s,
                             quantidade=I,
                             acessos=(A(gate.id, L, rota * I, I), A(up.id, L, rota * I, I), A(ativ.id, W, rota * I, I),
                                      A(inter.id, W, rota * I, I), A(si.id, W, rota * 5, 5)),
                             parametros={'M': M, 'CORPO': CORPO_MOE_ATIVAR})
                for j0 in range(0, 0 if m4 else H // 16, G):
                    c.tarefa('%s.down.r%d.s%d.t%d' % (prefixo, r, s, j0), Opcode.GEMM, requisicao=r, cabeca=s,
                             inicio=j0 * 16, quantidade=16 * G,
                             acessos=(A(inter.id, L, rota * I, I), A(si.id, L, rota * 5, 5), A(ids.id, L, rota, 1),
                                      A(w2.id, L, 0, w2.elementos, 16 * G * I), A(s2.id, L, 0, s2.elementos, 100),
                                      A(down.id, W, rota * H + j0 * 16, 16 * G)),
                             parametros={'M': M, 'N': H, 'K': I, 'TOPK': K, 'FP8': 1, 'TAMANHO': G,
                                         'CORPO': CORPO_MOE_DOWN})
            for j0 in range(0, H // 16 if m4 else 0, T4 or 1):  # M4: down das 10 rotas da linha + soma + (M2) final
                q, c0 = 16 * T4, j0 * 16
                c.tarefa('%s.down_combinar.r%d.t%d' % (prefixo, r, j0), Opcode.GEMM, requisicao=r, inicio=c0,
                         quantidade=q,
                         acessos=(A(ids.id, L, r * K, K), A(pesos.id, L, r * K, K), A(inter.id, L, r * K * I, K * I),
                                  A(si.id, L, r * K * 5, K * 5), A(w2.id, L, 0, w2.elementos, K * q * I),
                                  A(s2.id, L, 0, s2.elementos, K * 100))
                         + tuple(A(down.id, W, (r * K + s) * H + c0, q) for s in range(K))
                         + (A(y_f32.id, W, r * H + c0, q), A(y_bf16.id, W, r * H + c0, q))
                         + ((A(sdown.id, L, r * H + c0, q), A(logit_shared.id, L, r, 1),
                             A(saida.id, W, r * H + c0, q)) if fus else ()),
                         parametros={'M': M, 'N': H, 'K': I, 'TOPK': K, 'FP8': 1, 'TAMANHO': T4,
                                     'ORDEM_EXPERT_CRESCENTE': 1, 'CORPO': CORPO_MOE_DOWN_COMBINAR, **P2})
            for f0 in range(0, 0 if m4 else H, FC):
                c.tarefa('%s.combinar.r%d.f%d' % (prefixo, r, f0 // FC), Opcode.MOE_REDUZIR, requisicao=r,
                         inicio=f0, quantidade=FC,
                         acessos=(A(ids.id, L, r * K, K), A(pesos.id, L, r * K, K))
                         + tuple(A(down.id, L, (r * K + s) * H + f0, FC) for s in range(K))
                         + (A(y_f32.id, W, r * H + f0, FC), A(y_bf16.id, W, r * H + f0, FC))
                         + ((A(sdown.id, L, r * H + f0, FC), A(logit_shared.id, L, r, 1),
                             A(saida.id, W, r * H + f0, FC)) if fus else ()),
                         parametros={'M': M, 'TOPK': K, 'ORDEM_EXPERT_CRESCENTE': 1, 'CORPO': CORPO_MOE_COMBINAR,
                                     **P2})
    else:
        R, RB, Q, GU, DN = 10 * M, ag['RB'], ag['Q'], ag['GU'], ag['DN']
        PA = {'M': M, 'TOPK': K, 'GRUPOS': RB, 'PARTES': Q}
        tab = b('agrupado.blocos', (1 + R * (2 + RB) + R,), 'i32')
        yg = b('agrupado.gate_up', (R, 2 * I // 16, RB, 16), 'f32')
        ag_b = b('agrupado.ativacao', (R, RB, I), 'bf16')
        ig = b('agrupado.inter', (R, RB, I), 'fp8')
        sig = b('agrupado.si', (R, RB, I // 128), 'f32')
        yd = b('agrupado.down', (H // 16 // DN, R, DN, RB, 16), 'f32')
        fundido = bool(ag.get('AGRUPAR_FUNDIDO'))
        tb = ag.get('TRANSBORDO')  # MOE-SLOTS (exige ATIVAR_FUNDIDO)
        if tb and not ag.get('ATIVAR_FUNDIDO'):
            raise ValueError('MoE transbordo exige AGRUPAR_FUNDIDO e ATIVAR_FUNDIDO')
        if not fundido:
            c.tarefa('%s.agrupar' % prefixo, Opcode.COPIAR, quantidade=R,
                     acessos=(A(ids.id, L, 0, R), A(tab.id, W, 0, tab.elementos)),
                     parametros=dict(PA, TAMANHO=GU, CORPO=CORPO_MOE_AGRUPAR))
        ygb = 2 * I // 16 * RB * 16
        for q in range(Q):
            blocos = range(q, R, Q)
            for j0 in range(0, 2 * I // 16, GU):
                # MOE-FUSAO F1: com AGRUPAR_FUNDIDO o gate/up lê os ids e monta a tabela na LDS; a tarefa (slot 0,
                # tile 0) publica a tabela inteira (lida por ativar/down/combinar e pela reconstrução).
                c.tarefa('%s.gate_up.q%d.t%d' % (prefixo, q, j0), Opcode.GEMM, cabeca=q, inicio=j0 * 16,
                         quantidade=16 * GU,
                         acessos=(A(a8.id, L, 0, M * H), A(sa.id, L, 0, M * 20),
                                  A(ids.id, L, 0, R) if fundido else A(tab.id, L, 0, tab.elementos),
                                  A(w13.id, L, 0, w13.elementos, 16 * GU * H * RB),
                                  A(s13.id, L, 0, s13.elementos, 100))
                         + (tuple(A(yg.id, W, bb * ygb + j0 * RB * 16, GU * RB * 16) for bb in blocos) if not tb else
                            (A(yg.id, W, q * ygb + j0 * RB * 16, GU * RB * 16),)
                            + tuple(A(yg.id, W, bu * ygb + ju * RB * 16, tb['GU'] * RB * 16) for bu, ju, _ in
                                    unidades_transbordo(Q, R, 2 * I // 16, GU, q * (2 * I // 16 // GU) + j0 // GU, tb['GU'])))
                         + ((A(tab.id, W, 0, tab.elementos),) if fundido and q == 0 and j0 == 0 else ()),
                         parametros=dict(PA, N=I, K=H, FP8=1, TAMANHO=GU, CORPO=CORPO_MOE_GATE_UP_AGRUPADO,
                                         **({'ENTRADA_ISOLADA': 1} if fundido else {}),
                                         **({'HEAD_KV': tb['GU']} if tb else {})))
        ativ_fund = bool(ag.get('ATIVAR_FUNDIDO'))
        for q in range(0 if ativ_fund else Q):  # ativar por slot (blocos q, q+Q, ...)
            acc = (A(tab.id, L, 0, tab.elementos),)
            for bb in range(q, R, Q):
                acc += (A(yg.id, L, bb * ygb, ygb), A(ag_b.id, W, bb * RB * I, RB * I), A(ig.id, W, bb * RB * I, RB * I),
                        A(sig.id, W, bb * RB * 5, RB * 5))
            c.tarefa('%s.ativar.q%d' % (prefixo, q), Opcode.MLP_ATIVAR, cabeca=q, quantidade=I, acessos=acc,
                     parametros=dict(PA, TAMANHO=GU, CORPO=CORPO_MOE_ATIVAR_AGRUPADO))
        fx = R * DN * RB * 16
        for q in range(Q):
            blocos = range(q, q + 1) if tb else range(q, R, Q)
            for j0 in range(0, H // 16, DN):
                jg = j0 // DN
                acc = (A(tab.id, L, 0, tab.elementos), A(w2.id, L, 0, w2.elementos, 16 * DN * I * RB),
                       A(s2.id, L, 0, s2.elementos, 100))
                un = ()
                if tb:  # MOE-SLOTS: unidades de transbordo do down (faixa pu de RB*I/UO e RB*5/UO elementos)
                    go = tb['DN']
                    uo = H // 16 // go
                    CU, SU = RB * I // uo, RB * 5 // uo
                    for bu, ju, pu in unidades_transbordo(Q, R, H // 16, DN, q * (H // 16 // DN) + jg, go):
                        un += (A(yg.id, L, bu * ygb, ygb), A(ag_b.id, W, bu * RB * I + pu * CU, CU),
                               A(ig.id, W, bu * RB * I + pu * CU, CU), A(sig.id, W, bu * RB * 5 + pu * SU, SU),
                               A(yd.id, W, ((ju // DN * R + bu) * DN + ju % DN) * RB * 16, go * RB * 16))
                for bb in blocos:
                    if ativ_fund:  # MOE-FUSAO F2: Yg do bloco e as faixas jg de ativação/inter/escala publicadas aqui
                        NJ = H // 16 // DN
                        CA, CS = RB * I // NJ, RB * 5 // NJ
                        acc += (A(yg.id, L, bb * ygb, ygb), A(ag_b.id, W, bb * RB * I + jg * CA, CA),
                                A(ig.id, W, bb * RB * I + jg * CA, CA), A(sig.id, W, bb * RB * 5 + jg * CS, CS),
                                A(yd.id, W, (jg * R + bb) * DN * RB * 16, DN * RB * 16))
                    else:
                        acc += (A(ig.id, L, bb * RB * I, RB * I), A(sig.id, L, bb * RB * 5, RB * 5),
                                A(yd.id, W, (jg * R + bb) * DN * RB * 16, DN * RB * 16))
                c.tarefa('%s.down.q%d.t%d' % (prefixo, q, j0), Opcode.GEMM, cabeca=q, inicio=j0 * 16,
                         quantidade=16 * DN, acessos=acc + un,
                         parametros=dict(PA, N=H, K=I, FP8=1, TAMANHO=DN, CORPO=CORPO_MOE_DOWN_AGRUPADO,
                                         **({'ENTRADA_ISOLADA': 1} if ativ_fund else {}),
                                         **({'HEAD_KV': tb['DN']} if tb else {})))
        W16 = ag.get('FC', 16 * DN)  # faixa do combinar (divide 16*DN): lê a região inteira do grupo jg de Yd
        for f0 in range(0, H, W16):
            jg = f0 // (16 * DN)
            acc = (A(ids.id, L, 0, R), A(pesos.id, L, 0, R), A(tab.id, L, 0, tab.elementos), A(yd.id, L, jg * fx, fx))
            for r in range(M):
                acc += (A(y_f32.id, W, r * H + f0, W16), A(y_bf16.id, W, r * H + f0, W16))
            if fus:  # M2: combinação final da faixa de todas as linhas na mesma tarefa
                acc += tuple(A(sdown.id, L, r * H + f0, W16) for r in range(M)) + (A(logit_shared.id, L, 0, M),)
                acc += tuple(A(saida.id, W, r * H + f0, W16) for r in range(M))
            c.tarefa('%s.combinar.f%d' % (prefixo, f0 // W16), Opcode.MOE_REDUZIR, inicio=f0, quantidade=W16, acessos=acc,
                     parametros=dict(PA, TAMANHO=DN, ORDEM_EXPERT_CRESCENTE=1, CORPO=CORPO_MOE_COMBINAR_AGRUPADO))
    for r in range(M if conf else 0):  # PROF-MOE-2 (D-P3-1): conferência das escalas fora do caminho crítico
        c.tarefa('%s.conferir_escalas.r%d' % (prefixo, r), Opcode.COPIAR, requisicao=r, quantidade=K,
                 acessos=(A(ids.id, L, r * K, K), A(s13.id, L, 0, s13.elementos, K * 200),
                          A(s2.id, L, 0, s2.elementos, K * 100)),
                 parametros={'M': M, 'TOPK': K, 'CORPO': CORPO_MOE_CONFERIR_ESCALAS})
    for r in range(0 if fus else M):
        for f0 in range(0, H, FS):
            c.tarefa('%s.shared.combinar.r%d.f%d' % (prefixo, r, f0 // FS), Opcode.MOE_REDUZIR, requisicao=r,
                     inicio=f0, quantidade=FS,
                     acessos=(A(sdown.id, L, r * H + f0, FS), A(logit_shared.id, L, r, 1),
                              A(y_bf16.id, L, r * H + f0, FS), A(saida.id, W, r * H + f0, FS)),
                     parametros={'M': M, 'CORPO': CORPO_MOE_SHARED_COMBINAR, **P2})
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'bancos': [w13.id, s13.id, w2.id, s2.id], 'r78': True, 'agrupado': ag is not None, 'fusoes': fus,
            **({'reuso': dict(ru)} if ru else {}), **({'conferencia': True} if conf else {})}


def _emitir_reuso(c, prefixo, p, b, ru, a8, sa, ids, pesos, w13, s13, w2, s2, y_f32, y_bf16, sdown, logit_shared,
                  saida, fus):
    """PROF-MOE-2: routed por blocos de rotas do mesmo expert (plano_reuso_608), nos mesmos buffers/layouts do
    agrupado R78 (`agrupado.*`, reconstruídos por rota em desagrupar_moe): gate/up (CORPO 57) por (slot, GU tiles),
    down (CORPO 58, com SiLU*up + quant no prólogo) por (slot, DN tiles) e combinar (CORPO 55) por faixa de FC
    colunas de todas as linhas. O slot q faz os blocos q, q+Q, ...: um acesso por bloco (como o agrupado R78). A
    tarefa (slot 0, tile 0) do gate/up publica a tabela de blocos (lida pelo combinar e pela reconstrução); as demais
    refazem a mesma tabela em LDS a partir dos ids."""
    from grafo.abi import CORPO_MOE_COMBINAR_AGRUPADO, CORPO_MOE_DOWN_REUSO, CORPO_MOE_GATE_UP_REUSO
    from grafo.descritores import Acesso as A, Modo, Opcode
    L, W = Modo.LER, Modo.GRAVAR
    M, H, I, K = p['M'], p['H'], p['I'], p['TOPK']
    R, RB, Q, GU, DN, FC = 10 * M, ru['RB'], ru['Q'], ru['GU'], ru['DN'], ru['FC']
    NJ = H // 16 // DN
    if 2 * I // 16 % GU or GU % 4 or (I // 16) % GU or H // 16 % DN or DN % 4 or (RB * 5) % NJ or (16 * DN) % FC \
            or not 1 <= Q <= R:
        raise ValueError('Plano reuso PROF-MOE-2 inconsistente: %r' % (ru,))
    PA = {'M': M, 'TOPK': K, 'GRUPOS': RB, 'PARTES': Q}
    tab = b('agrupado.blocos', (1 + R * (2 + RB) + R,), 'i32')
    yg = b('agrupado.gate_up', (R, 2 * I // 16, RB, 16), 'f32')
    ag_b = b('agrupado.ativacao', (R, RB, I), 'bf16')
    ig = b('agrupado.inter', (R, RB, I), 'fp8')
    sig = b('agrupado.si', (R, RB, I // 128), 'f32')
    yd = b('agrupado.down', (H // 16 // DN, R, DN, RB, 16), 'f32')
    ygb = 2 * I // 16 * RB * 16
    for q in range(Q):  # slots em ordem: os ocupados (q < nblocos) vêm primeiro na fila
        blocos = range(q, R, Q)
        for j0 in range(0, 2 * I // 16, GU):
            c.tarefa('%s.reuso.gate_up.q%d.t%d' % (prefixo, q, j0), Opcode.GEMM, cabeca=q, inicio=j0 * 16,
                     quantidade=16 * GU,
                     acessos=(A(a8.id, L, 0, M * H), A(sa.id, L, 0, M * 20), A(ids.id, L, 0, R),
                              A(w13.id, L, 0, w13.elementos, 16 * GU * H), A(s13.id, L, 0, s13.elementos, 100))
                     + tuple(A(yg.id, W, bb * ygb + j0 * RB * 16, GU * RB * 16) for bb in blocos)
                     + ((A(tab.id, W, 0, tab.elementos),) if q == 0 and j0 == 0 else ()),
                     parametros=dict(PA, N=I, K=H, FP8=1, TAMANHO=GU, CORPO=CORPO_MOE_GATE_UP_REUSO))
    CA, CS = RB * I // NJ, RB * 5 // NJ
    fx = R * DN * RB * 16
    for q in range(Q):
        blocos = range(q, R, Q)
        for jg in range(NJ):
            acc = (A(ids.id, L, 0, R), A(w2.id, L, 0, w2.elementos, 16 * DN * I), A(s2.id, L, 0, s2.elementos, 100))
            for bb in blocos:
                acc += (A(yg.id, L, bb * ygb, ygb), A(ag_b.id, W, bb * RB * I + jg * CA, CA),
                        A(ig.id, W, bb * RB * I + jg * CA, CA), A(sig.id, W, bb * RB * 5 + jg * CS, CS),
                        A(yd.id, W, (jg * R + bb) * DN * RB * 16, DN * RB * 16))
            c.tarefa('%s.reuso.down.q%d.t%d' % (prefixo, q, jg * DN), Opcode.GEMM, cabeca=q, inicio=jg * DN * 16,
                     quantidade=16 * DN, acessos=acc,
                     parametros=dict(PA, N=H, K=I, FP8=1, TAMANHO=DN, CORPO=CORPO_MOE_DOWN_REUSO))
    for f0 in range(0, H, FC):  # CORPO 55 (r92_combinar_agrupado), o mesmo combinar do agrupado R78
        jg = f0 // (16 * DN)
        acc = (A(ids.id, L, 0, R), A(pesos.id, L, 0, R), A(tab.id, L, 0, tab.elementos), A(yd.id, L, jg * fx, fx))
        for r in range(M):
            acc += (A(y_f32.id, W, r * H + f0, FC), A(y_bf16.id, W, r * H + f0, FC))
        if fus:  # M2: combinação final da faixa de todas as linhas na mesma tarefa
            acc += tuple(A(sdown.id, L, r * H + f0, FC) for r in range(M)) + (A(logit_shared.id, L, 0, M),)
            acc += tuple(A(saida.id, W, r * H + f0, FC) for r in range(M))
        c.tarefa('%s.combinar.f%d' % (prefixo, f0 // FC), Opcode.MOE_REDUZIR, inicio=f0, quantidade=FC, acessos=acc,
                 parametros=dict(PA, TAMANHO=DN, ORDEM_EXPERT_CRESCENTE=1, CORPO=CORPO_MOE_COMBINAR_AGRUPADO))


def desagrupar_moe(graph, ler, torch):
    """R78 (revisão Astra 19, item 5): desfaz o layout por bloco do MoE agrupado pela tabela inversa e devolve os
    intermediários POR ROTA no layout de routed.* (gate/up F32 [M,10,640], ativacao BF16, inter FP8, si F32
    [M,10,5], down F32 [M,10,2560]), para o SHA ser comparado por bits com o caminho por rota (D-R47-1 usa o
    `down` do próprio candidato). Confere a bijeção rota <-> (bloco, linha): cada rota aparece uma vez, em bloco
    válido (< nblocos) do seu expert, linha < linhas do bloco, e cada (bloco, linha) válido tem uma rota.
    `ler(nome)` devolve o tensor do buffer com a forma da lista (mesma dtype de bytes). Só leitura."""
    nomes = {b.nome: b for b in graph.buffers}
    saida, provas = {}, []
    for nome in sorted(n for n in nomes if n.endswith('.agrupado.blocos')):
        pre = nome[:-len('.agrupado.blocos')]
        tab = ler(nome).reshape(-1).to('cpu').tolist()
        yg = ler(pre + '.agrupado.gate_up')
        R, _, RB, _ = nomes[pre + '.agrupado.gate_up'].forma
        DN = nomes[pre + '.agrupado.down'].forma[2]
        ids = ler(pre + '.router.ids').reshape(-1).to('cpu').tolist()
        M, I, H = R // 10, 640, 2560
        nb, inv = tab[0], tab[1 + R * (2 + RB):1 + R * (2 + RB) + R]
        visto, erros = set(), []
        for rota, pi in enumerate(inv):
            b, i = divmod(pi, RB)
            base = 1 + b * (2 + RB)
            if not (0 <= b < nb) or i >= tab[base + 1] or tab[base + 2 + i] != rota or tab[base] != ids[rota]:
                erros.append(rota)
            visto.add(pi)
        validos = sum(tab[1 + b * (2 + RB) + 1] for b in range(nb))
        ok = not erros and len(visto) == R == validos
        provas.append(dict(prefixo=pre, rotas=R, blocos=nb, linhas_validas=validos, bijecao=ok,
                           rotas_inconsistentes=erros[:8]))
        if not ok:
            continue
        dev = yg.device
        pi = torch.tensor(inv, dtype=torch.int64, device=dev)
        bb, ii = pi // RB, pi % RB
        jc = torch.arange(I, device=dev)
        g = yg[bb[:, None], (jc // 16)[None, :], ii[:, None], (jc % 16)[None, :]]
        u = yg[bb[:, None], (I // 16 + jc // 16)[None, :], ii[:, None], (jc % 16)[None, :]]
        saida[pre + '.routed.gate'] = g.reshape(M, 10, I)
        saida[pre + '.routed.up'] = u.reshape(M, 10, I)
        for suf, n in (('ativacao', I), ('inter', I), ('si', I // 128)):
            x = ler(pre + '.agrupado.' + suf)
            saida[pre + '.routed.' + suf] = x[bb, ii].reshape(M, 10, n)
        yd = ler(pre + '.agrupado.down')
        c = torch.arange(H, device=dev)
        d = yd[(c // (16 * DN))[None, :], bb[:, None], ((c // 16) % DN)[None, :], ii[:, None], (c % 16)[None, :]]
        saida[pre + '.routed.down'] = d.reshape(M, 10, H)
    return saida, provas


# PORTE-395 §9.moe (PORTE-GFX1151-STUBS.md, porte395-integ a37b219b): MoE W4A16 MXFP4 da F3-MoE no persistente do
# gfx1151. Quatro classes (ROTEADOR CORPO 40 MOE_ROTEAR, GATE_UP 43 GEMM, DOWN 45 GEMM, COMBINAR 46 MOE_REDUZIR), o
# compartilhado como expert 512 dos bancos e a saída Y F32. Constantes do "Contrato para F6": blocos do roteador da
# F3 (candidato::blocos), elementos de TRAB e TAB, bytes por expert de peso MXFP4 U8 e de escala E8M0 U8, linhas
# compactas por token (10 roteados + o compartilhado).
FORMA_MOE_W4A16_395 = 'W4A16_395'
MOE_W4A16_BLOCOS = MOE['E'] // 8
MOE_W4A16_TRAB_F32 = 64 + 64 * MOE['E']
MOE_W4A16_TAB_I32 = 4 + (MOE['E'] + 1) * 84 + 64 + 64 * dimensao('MOE_PARCELAS')
MOE_W4A16_PESO_U8 = MOE['I'] * MOE['H'] // 2  # dois pesos FP4 por byte
MOE_W4A16_ESCALA_U8 = MOE['I'] * MOE['H'] // 32  # uma escala por grupo de 32
MOE_W4A16_LINHAS_TOKEN = dimensao('MOE_PARCELAS')
# §9.moe-w8: experts do MTP em INT8 por canal (bancos [513][640][2560] e [513][2560][640] em binding FP8 de 1 B, escala
# F32 por linha de saída), caminho VALU com M <= 8 (MW8_M_MAX).
FORMA_MOE_W8A16_395 = 'W8A16_395'
MOE_W8A16_M_MAX = 8


def plano_moe_w8a16_395(*, tokens, partes=80, faixa_combinar=256, tamanho=1):
    """Plano da camada MoE W8A16 do gfx1151 (§9.moe-w8, experts do MTP), com a partição da prova da MOE-W8.

    @param tokens: M (1..8, caminho VALU)
    @param partes: P, tarefas de GATE_UP e de DOWN (80 = grid, como na prova)
    @param faixa_combinar: q, colunas por tarefa do COMBINAR (256 na prova)
    @param tamanho: TAMANHO, linhas por wave e passada (1 na prova; até 160 no GATE_UP e 640 no DOWN)
    @return: dict do plano com forma = FORMA_MOE_W8A16_395
    @throws ValueError: forma fora do contrato
    @llmdoc ROTEADOR e COMBINAR são os da W4A16; as contagens por classe também (tarefas_moe_w4a16_395).
    """
    if (any(type(x) is not int for x in (tokens, partes, faixa_combinar, tamanho))
            or not 1 <= tokens <= MOE_W8A16_M_MAX or partes < 1 or not 1 <= faixa_combinar <= MOE['H']
            or not 1 <= tamanho <= MOE['I'] // 4):
        raise ValueError('MoE W8A16 (§9.moe-w8) exige M 1..8, P >= 1, q 1..2560 e TAMANHO 1..160')
    return dict(MOE, M=tokens, forma=FORMA_MOE_W8A16_395, P=partes, Q=faixa_combinar, TAMANHO=tamanho)


def plano_moe_w4a16_395(*, tokens, partes=80, faixa_combinar=256, tamanho=1):
    """Plano da camada MoE W4A16 do gfx1151 (§9.moe), com a partição recomendada pela medição da INTEG.

    @param tokens: M (1..64)
    @param partes: P, tarefas de GATE_UP e de DOWN (80 = grid; P = 160 mediu 12% pior no M = 1)
    @param faixa_combinar: q, colunas por tarefa do COMBINAR (256 na prova)
    @param tamanho: TAMANHO, ladrilhos por wave (1..40; 1 na prova, 2 e 4 mediram igual)
    @return: dict do plano com forma = FORMA_MOE_W4A16_395
    @throws ValueError: forma fora do contrato
    @llmdoc Tarefas por camada: 64 ROTEADOR + P GATE_UP + P DOWN + M·⌈2560/q⌉ COMBINAR (M1: 234; M4: 264).
    """
    if (any(type(x) is not int for x in (tokens, partes, faixa_combinar, tamanho)) or not 1 <= tokens <= 64
            or partes < 1 or not 1 <= faixa_combinar <= MOE['H'] or not 1 <= tamanho <= 40):
        raise ValueError('MoE W4A16 (§9.moe) exige M 1..64, P >= 1, q 1..2560 e TAMANHO 1..40')
    return dict(MOE, M=tokens, forma=FORMA_MOE_W4A16_395, P=partes, Q=faixa_combinar, TAMANHO=tamanho)


def tarefas_moe_w4a16_395(p):
    """Contagem por classe da camada MoE W4A16 (§9.moe).

    @param p: plano de plano_moe_w4a16_395
    @return: dict classe -> tarefas, com 'total'
    """
    r = {'ROTEADOR': MOE_W4A16_BLOCOS, 'GATE_UP': p['P'], 'DOWN': p['P'],
         'COMBINAR': p['M'] * -(-p['H'] // p['Q'])}
    r['total'] = sum(r.values())
    return r


def marcar_grupo_por_inicio(c, ids):
    """Marca o grupo cooperativo de uma classe MoE W4A16 com o item = início da tarefa (o espelho do host).

    @param c: construtor do grafo
    @param ids: ids das tarefas do grupo; tarefa k com inicio = k e quantidade = len(ids)
    @return: None
    @throws ValueError: início/quantidade fora da convenção ou grupo recusado por Construtor.marcar_grupo_cooperativo
    @llmdoc Os contratos W4A16 do gfx1151 têm classes em que todas as tarefas gravam o mesmo span inteiro (TAB,
        TRAB, IDS e PESOS no ROTEADOR; H no GATE_UP; YS no DOWN) e não há aresta entre tarefas da mesma classe (§9.moe,
        "Arestas"). O host (contratos_w8a16_host.h, moe) registra cada tarefa com itens [inicio, inicio+1) de
        quantidade; aqui a mesma marcação vai para o grafo, e grafo.validacao aceita a sobreposição só dentro dela.
    """
    ts = [c.tarefas[i] for i in ids]
    if any(t.inicio != k or t.quantidade != len(ids) for k, t in enumerate(ts)):
        raise ValueError('Grupo MoE W4A16 exige inicio = k e quantidade = membros')
    c.marcar_grupo_cooperativo(ids, [(t.inicio, t.inicio + 1) for t in ts], len(ids))


def _emitir_camada_moe_w4a16_395(c, prefixo, mixed, saida, p):
    """Camada MoE W4A16 (§9.moe) ou W8A16 (§9.moe-w8) do gfx1151: ROTEADOR -> GATE_UP -> DOWN -> COMBINAR.

    @param c: construtor do grafo
    @param prefixo: alias da camada (model.layers.N.mlp; mtp.layers.0.mlp no draft a16)
    @param mixed: X, hidden normalizado BF16 [M][2560]
    @param saida: Y F32 [M][2560] (saída do bloco lida pelo combine + norma HC W8A16)
    @param p: plano de plano_moe_w4a16_395 ou de plano_moe_w8a16_395
    @return: dict com prefixo, faixa de tarefas, saída e contagem por classe
    @throws ValueError: plano ou fronteira fora do contrato
    @llmdoc Acessos na ordem e com os spans do contrato (modo 1 ler, 2 gravar, 3 ambos; início 0 salvo o a2 do
        COMBINAR). TRAB é estado (zerado pelo host na carga; o kernel o deixa zerado nos contadores) e TAB temporário,
        os dois da camada. W4A16: bancos MXFP4 U8 e E8M0 U8 [513][...] em binding FP8 de 1 B; W8A16: pesos INT8
        [513][640][2560] (gate, up) e [513][2560][640] (down) em binding FP8 de 1 B e escalas F32 [513][linhas] (o a3
        F32 é o que o device distingue); nos dois o expert 512 é o compartilhado. Os nomes da W8A16 levam `w8a16` no
        lugar de `w4a16`. As leituras do router declaram transferidos = 8 linhas por bloco (o corpo lê 8 linhas de
        W_gate). Arestas: as das faixas, sem as internas de cada classe, que vira grupo cooperativo marcado
        (marcar_grupo_por_inicio).
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    M, H, I, E, K, P, Q = p['M'], p['H'], p['I'], p['E'], p['TOPK'], p['P'], p['Q']
    w8 = p.get('forma') == FORMA_MOE_W8A16_395
    if (p.get('forma') not in (FORMA_MOE_W4A16_395, FORMA_MOE_W8A16_395) or mixed.forma != (M, H)
            or saida.forma != (M, H) or mixed.dtype != 'bf16' or saida.dtype != 'f32'
            or saida.categoria in ('peso', 'entrada')):
        raise ValueError('MoE W4A16/W8A16 (§9.moe) exige plano do gfx1151, X M x 2560 BF16 e Y M x 2560 F32')
    tag = 'w8a16' if w8 else 'w4a16'
    b = lambda nome, forma, dtype, cat='temporario': c.buffer(prefixo + '.' + nome, forma, dtype, cat)
    wr = b('gate.weight', (E, H), 'bf16', 'peso')
    ws = b('shared_expert_gate.weight', (H,), 'bf16', 'peso')
    trab = b(tag + '.trabalho', (MOE_W4A16_TRAB_F32,), 'f32', 'estado')
    ids = b(tag + '.ids', (M, K), 'i32')
    pesos = b(tag + '.pesos', (M, K), 'f32')
    tab = b(tag + '.tabela', (MOE_W4A16_TAB_I32,), 'i32')
    if w8:
        linhas = {'gate': (I, H), 'up': (I, H), 'down': (H, I)}
        banco = {}
        for mat, (n, k) in linhas.items():
            banco[mat + '_weight'] = b('experts.w8a16.%s_weight' % mat, (E + 1, n, k), 'fp8', 'peso')
            banco[mat + '_scale'] = b('experts.w8a16.%s_scale' % mat, (E + 1, n), 'f32', 'peso')
    else:
        banco = {n: b('experts.w4a16.' + n, (E + 1, MOE_W4A16_PESO_U8 if n.endswith('weight') else MOE_W4A16_ESCALA_U8),
                      'fp8', 'peso')
                 for n in ('gate_weight', 'gate_scale', 'up_weight', 'up_scale', 'down_weight', 'down_scale')}
    lt = M * MOE_W4A16_LINHAS_TOKEN
    h = b(tag + '.h', (lt, I), 'bf16')
    ys = b(tag + '.y_slot', (lt, H), 'f32')
    L, W, LW = Modo.LER, Modo.GRAVAR, Modo.LER_GRAVAR
    todo = lambda x, modo=L: A(x.id, modo, 0, x.elementos)
    base = {'M': M}
    t0 = len(c.tarefas)
    grupo = []
    for bl in range(MOE_W4A16_BLOCOS):
        grupo.append(c.tarefa('%s.%s.roteador.%d' % (prefixo, tag, bl), Opcode.MOE_ROTEAR, inicio=bl,
                              quantidade=MOE_W4A16_BLOCOS,
                              acessos=(A(mixed.id, L, 0, M * H), A(wr.id, L, 0, E * H, 8 * H), todo(ws),
                                       todo(trab, LW), A(ids.id, W, 0, M * K), A(pesos.id, W, 0, M * K),
                                       todo(tab, W)),
                              parametros={**base, 'CORPO': CORPO_MOE_PROJECOES}).id)
    marcar_grupo_por_inicio(c, grupo)
    grupo = []
    for parte in range(P):
        grupo.append(c.tarefa('%s.%s.gate_up.%d' % (prefixo, tag, parte), Opcode.GEMM, inicio=parte, quantidade=P,
                              acessos=(A(mixed.id, L, 0, M * H), todo(tab), todo(banco['gate_weight']),
                                       todo(banco['gate_scale']), todo(banco['up_weight']), todo(banco['up_scale']),
                                       todo(h, W)),
                              parametros={**base, 'TAMANHO': p['TAMANHO'], 'CORPO': CORPO_MOE_GATE_UP}).id)
    marcar_grupo_por_inicio(c, grupo)
    grupo = []
    for parte in range(P):
        grupo.append(c.tarefa('%s.%s.down.%d' % (prefixo, tag, parte), Opcode.GEMM, inicio=parte, quantidade=P,
                              acessos=(todo(tab), todo(h), todo(banco['down_weight']), todo(banco['down_scale']),
                                       todo(ys, W)),
                              parametros={**base, 'TAMANHO': p['TAMANHO'], 'CORPO': CORPO_MOE_DOWN}).id)
    marcar_grupo_por_inicio(c, grupo)
    for m in range(M):
        for c0 in range(0, H, Q):
            q = min(Q, H - c0)
            c.tarefa('%s.%s.combinar.%d.%d' % (prefixo, tag, m, c0), Opcode.MOE_REDUZIR, cabeca=m, inicio=c0,
                     quantidade=q, acessos=(todo(tab), todo(ys), A(saida.id, W, m * H + c0, q)),
                     parametros={**base, 'CORPO': CORPO_MOE_COMBINAR})
    return {'prefixo': prefixo, 'tarefas': [t0, len(c.tarefas) - 1], 'saida': saida.id,
            'por_classe': tarefas_moe_w4a16_395(p)}


def prefixo_moe(alvo):
    """Owner ATOM do bloco mlp: `model.layers.N.mlp` (target) / `draft::model.layers.0.mlp`."""
    base = 'model.layers.%d.mlp' % alvo.camada
    return base if alvo.modelo == 'target' else 'draft::' + base


def grafo_camada_48_u5(*, requests, tokens_request, draft=True, segmento=None, camadas_gdn=None,
                       camadas_moe=None, moe_draft=True, tiles_por_tarefa=None,
                       validar_estrutura=True, ple=True, **plano_gdn):
    """Lista U5: HC U2 + camadas GDN U3 (+PLE U3b) + MoE U5 das camadas pedidas (+ draft) na mesma lista.

    attn GDN → emitir_camada_gdn; mlp → emitir_camada_moe. QSA continua externo (U4).
    R33: delega ao gerador único do passo (passo_composto_r33_mi300.grafo_passo_composto).
    """
    from runtime.passo_composto_r33_mi300 import grafo_passo_composto
    if camadas_moe is None:
        camadas_moe = tuple(range(dimensao('CAMADAS')))
    return grafo_passo_composto(requests=requests, tokens_request=tokens_request, draft=draft, segmento=segmento,
                                camadas_gdn=camadas_gdn, ple=ple, moe=True, camadas_moe=camadas_moe,
                                moe_draft=moe_draft, tiles_por_tarefa=tiles_por_tarefa,
                                validar_estrutura=validar_estrutura, prova='camada-48-u5-moe', limites=LIMITES_U5,
                                **plano_gdn)


def grafo_moe_isolado(*, tokens, tiles_por_tarefa=None, validar_estrutura=True, r78=False, agrupado=False,
                      fusoes=False, m4=False, onda=False, onda12=False, reuso=False, conferencia=False,
                      equilibrio=False, grid=None, arquitetura=None):
    """Uma camada MoE sozinha (mixed de entrada readonly → bloco.saida): o segmento da
    prova GPU por replay frio contra o owner provar_moe_native_real_mi300.py."""
    from grafo.descritores import Construtor, Grafo, Opcode
    p = plano_moe_u5(tokens=tokens, tiles_por_tarefa=tiles_por_tarefa, r78=r78, agrupado=agrupado, fusoes=fusoes, m4=m4,
                     grid=grid, arquitetura=arquitetura,
                     **({'onda': True} if onda else {}), **({'onda12': True} if onda12 else {}),
                     **({'reuso': reuso} if reuso else {}), **({'conferencia': True} if conferencia else {}),
                     **({'equilibrio': True} if equilibrio else {}))
    c = Construtor()
    mixed = c.buffer('model.layers.0.mlp_hyper_connection.mix.saida', (tokens, 2560), 'bf16', 'entrada')
    saida = c.buffer('model.layers.0.mlp_hyper_connection.bloco.saida', (tokens, 2560), 'bf16', 'intermediario')
    info = emitir_camada_moe(c, 'model.layers.0.mlp', mixed, saida, p)
    c.tarefa('fim', Opcode.FIM, dependencias=tuple(range(len(c.tarefas))))
    g = Grafo(c.buffers, c.tarefas, {'prova': 'moe-u5-isolado', 'lote': tokens, 'plano_moe': p,
                                     'camadas_moe': [info], 'limites': LIMITES_U5}, tuple(c.grupos_cooperativos))
    if validar_estrutura:
        from grafo.validacao import validar
        validar(g)
    return g


def planejar_vinculos_u5(graph):
    """(elementos, dtype, imutavel) por buffer; endereços vêm do caller."""
    codigo = {'f32': 1, 'bf16': 2, 'fp8': 3, 'i32': 4, 'i64': 5}
    return [(b.elementos, codigo[b.dtype], int(b.categoria in ('peso', 'entrada'))) for b in graph.buffers]


STRIDE_EXPERT = {'.experts.w13_weight': 2 * MOE['I'] * MOE['H'], '.experts.w13_weight_scale': 200 * 4,
                 '.experts.w2_weight': MOE['H'] * MOE['I'], '.experts.w2_weight_scale': 100 * 4}


def catalogo_u5(graph, enderecos):
    """Catálogo plano [nbuffers*512] para os bancos MoE: base + expert*stride
    (layout contíguo por expert dos bancos FP8 do ATOM). Demais buffers: 0.

    @param graph: grafo U5 (buffers com nome e id)
    @param enderecos: dict id do buffer -> endereço base (int positivo)
    @return: list[int] com nbuffers*512 entradas
    @throws ValueError: endereço de banco MoE inválido
    @llmdoc STRIDE_EXPERT dá o passo em bytes de cada banco por expert.
    """
    cat = [0] * (len(graph.buffers) * 512)
    for b in graph.buffers:
        sufixo = next((s for s in STRIDE_EXPERT if b.nome.endswith(s)), None)
        if sufixo is None:
            continue
        base = enderecos[b.id]
        if type(base) is not int or base <= 0:
            raise ValueError('Endereço de banco MoE inválido: ' + b.nome)
        for e in range(512):
            cat[b.id * 512 + e] = base + e * STRIDE_EXPERT[sufixo]
    return cat


def conferir_lista_u5(graph):
    """Auditoria linear independente: as regras U3 (ativações writer único/RAW direto e
    estados GDN versionados) valem sem mudança; o MoE só tem ativações."""
    from runtime.gdn_composto_u3_mi300 import conferir_lista_u3
    return conferir_lista_u3(graph)


FORMAS = tuple((b, t) for b in range(1, 9) for t in (1, 4))


def contagens_por_forma(formas=FORMAS, *, camadas_moe=48, draft=True):
    """Tarefas MoE por camada e no passo (48 target + draft), por forma B x T (estático)."""
    tabela = []
    for b, t in formas:
        p = plano_moe_u5(tokens=b * t)
        camada = tarefas_moe_por_camada(p)['total']
        tabela.append({'B': b, 'T': t, 'M': b * t, 'G': p['G'], 'por_camada': camada,
                       'passo': camada * (camadas_moe + int(draft))})
    return tabela


def lancamentos_por_passo():
    """Lançamentos por passo de decode (leitura estática dos owners, sem GPU).

    Referência por kernels separados (projeções, router, tiles roteados e shared fora da lista): por camada MoE
    3 hipMemsetAsync (erro/etapas/visitas) + 2 projeções + 1 router + 5 tiles roteados +
    4 shared = 12 kernels + 3 memsets + 1 evento. U5: 0 lançamentos MoE fora da lista.

    @return: dict com as contagens por camada e por passo, as fronteiras U3/U5 e os lançamentos removidos
    @llmdoc Contagem estática; latência e ocupação só por medição GPU.
    """
    por_camada = {'hipMemsetAsync': 3, 'kernels': 12, 'eventos': 1}
    moe = 48
    return {'producao_por_camada_moe': por_camada,
            'producao_por_passo': {k: v * (moe + 1) for k, v in por_camada.items()},
            'U3_GDN': {'children': 64, 'externos': '12 QSA + 48 MoE target, QSA + MoE draft'},
            'U5_MoE': {'children_target': 12 + 1, 'children_draft': 2, 'total': 15,
                       'nota': 'fronteiras restantes só QSA (12 target + draft) e PLE camada 1; '
                               'U4+U5: 1 child target + 1 draft'},
            'removidos_por_camada_moe': ['3 memsets de controle', 'projeções merged + publicação',
                                         'router top-k', '5 kernels tiles roteados', '4 kernels shared',
                                         'evento final MoE', 'fronteira HC mlp (1 child U2/U3)'],
            'nota': 'contagem estática; latência/ocupação só por medição GPU'}
