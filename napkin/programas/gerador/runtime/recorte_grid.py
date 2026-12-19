"""Recorte dos níveis largos do programa estático pelo grid persistente do alvo (PORTE-395, granularidade).

Responsabilidades:
- `recorte_do_alvo`: tabela de recorte por classe do alvo resolvido (só o gfx1151 tem tabela; nos alvos CDNA a
  resposta é None e os emissores ficam byte a byte no plano de antes);
- `faixas_recorte`: partição de N colunas em `ondas` x grid tarefas contíguas e quase iguais, alinhadas ao tile do
  corpo e sem atravessar as fronteiras de segmento que a classe declarar;
- `tarefas_por_onda`: número de tarefas de um nível recortado (ondas x grid).

A GDN do gfx1151 é a exceção medida: o in_proj e o out_proj W8A16 usam as larguras fixas do contrato da §9.gdnrec
(PORTE-GFX1151-STUBS.md), aplicadas em gdn_composto_u3_mi300.faixas_densa.

Lição de origem (docs/PORTE-395-LICOES-MI300.md §6.2, ramo porte395-doc): com o grid 80 da sonda da F4, os níveis de
400–515 tarefas herdados do MI300X (gate_up, in_proj) dão 5–7 tarefas em série por CTA, e cada uma paga o custo fixo
do laço do persistente. No 395 o passo é limitado por banda: uma tarefa por CTA por nível (ondas = 1), mais larga, lê
o mesmo número de bytes com um custo fixo só. A largura de cada classe é parâmetro (ondas, alinhamento), não constante
herdada.

@package napkin.programas.gerador.runtime
@llmdoc Só CPU, sem estado mutável. A tabela é a do gfx1151; ondas = 1 nas classes recortadas é [E] (a escolha vem da
    conta do custo fixo por tarefa, não de medida por classe no 395); as larguras da GDN são as medidas na INTEG.
"""

# Classes recortadas no gfx1151 (grid persistente 80): ondas = tarefas por CTA no nível; alinhamento = colunas do
# tile do corpo (16 = tile WMMA/linha de saída do GEMV); fronteiras = colunas em que a tarefa não pode atravessar
# (segmentos com consumidores diferentes).
RECORTE_GFX1151 = {
    # in_proj_qkvzba W8A16 da GDN [16480, 2560]: colunas por tarefa pelo M (teto de M, colunas), o contrato da
    # §9.gdnrec (PORTE-GFX1151-STUBS.md, medido na INTEG: 160 -> 208 -> 256 colunas tiram a 2ª rodada das CTAs no
    # M 32/64); M <= 3 e M 5..16 -> 103 tarefas de 160. M 4 (verify do MTP): 208 colunas -> 80 tarefas (79 de 208 e
    # uma de 48), uma rodada no grid 80; com 160, 23 CTAs faziam 2 tarefas em série e a CONV-QK, as COLUNAS e a PORTA
    # (que leem a linha inteira do qkvzba) esperavam essa 2ª rodada. A conta por coluna do anel M4 não depende da
    # faixa (bits iguais).
    'gdn_in_proj': dict(colunas=((3, 160), (4, 208), (16, 160), (32, 208), (64, 256))),
    # out_proj W8A16 da GDN [2560, 6144]: 160 tiles de 16 -> 80 faixas de 32 colunas; acima de M 32, faixas de 64
    # (out64 medido na INTEG: 64 colunas 229 us contra 415 us com 32).
    'gdn_out_proj': dict(ondas=1, alinhamento=16, m_largo=32, colunas_largo=64),
    # MoE por expert distinto (reuso): Q slots (o slot q faz os blocos q, q+Q, ...); gate/up = Q x 80 / GU e
    # down = Q x 160 / DN tarefas, com GU e DN escolhidos para dar ondas x grid. Q [E]: ~22 experts distintos por camada
    # no M4 (PLANO-PORTE-395 §5) -> 20 slots (2 blocos de transbordo); M8 40. Combinar em faixas de 32 colunas (80).
    'moe_reuso': dict(ondas=1, slots={4: 20, 8: 40}, FC=32),
    # up+misturar do HC (W up [10240, 320], 4 ramos): 2560 colunas de mixed -> 80 faixas de 32.
    'hc_upmix': dict(ondas=1, alinhamento=16),
    # Projeções da QSA por bloco de 16 linhas: qkv [13312, 2560] -> 80 faixas de 160/176 colunas; indexer [640] -> 40
    # tiles de 16 (abaixo do grid); o_proj [2560, 6144] -> 80 de 32.
    'qsa_proj': dict(ondas=1, alinhamento=16),
    # Down do expert compartilhado [2560, 640]: 160 tiles de 16 -> 80 faixas de 32 (o gate/up já sai em 80 de 16).
    'moe_shared_down': dict(ondas=1, alinhamento=16),
    # Projeções key/value do PLE (camada 1): key [10240, 2560] -> 80 faixas de 128; value [2560, 2560] -> 80 de 32.
    'ple_proj': dict(ondas=1, alinhamento=16),
    # Atenção split da QSA (contexto selecionado de 2051 tokens): 2 cabeças KV x M linhas x S partições <= 80; M4 ->
    # S = 10 (80 tarefas), M1 -> S = 33 (66). Blocos de 32 ou 64 tokens.
    'qsa_split': dict(ondas=1, block_n=(32, 64)),
    # GEMM HC sem GSU (o up N10240 no prefill, M > 16, fora do up+mix): ondas x grid tarefas somando os blocos de 16
    # linhas (M64: 4 blocos x 20 faixas de 512 colunas).
    'hc_gemm': dict(ondas=1),
}
RECORTES = {'gfx1151': RECORTE_GFX1151}
# Teto de M (linhas por camada) dos emissores no alvo: o prefill do 395 é o decode em blocos de até 64 tokens
# (PLANO-PORTE-395 §3; as primitivas da F3 vão até M = 64). Fora da tabela: o teto de 32 do MI300.
M_MAXIMO_POR_ALVO = {'gfx1151': 64}
M_MAXIMO_CDNA = 32


def m_maximo(alvo=None):
    """Teto de M (tokens por camada) dos emissores no alvo.

    @param alvo: nome do alvo ou None (resolvido)
    @return: int (64 no gfx1151, 32 nos CDNA)
    @llmdoc Quem chama só sobe o teto; as formas de decode dos CDNA ficam com os conjuntos de antes.
    """
    from runtime.alvo_gpu import alvo as alvo_da_tabela, resolver_alvo
    gfx = alvo_da_tabela(alvo).gfx if alvo is not None else resolver_alvo().gfx
    return M_MAXIMO_POR_ALVO.get(gfx, M_MAXIMO_CDNA)


def recorte_do_alvo(alvo=None):
    """Tabela de recorte do alvo (resolvido quando `alvo` é None), ou None quando o alvo não recorta.

    @param alvo: nome do alvo ('gfx942' | 'gfx950' | 'gfx1151') ou None (runtime/alvo_gpu.resolver_alvo)
    @return: dict classe -> parâmetros, ou None
    @throws ValueError: alvo fora da tabela de alvos
    @llmdoc Nos alvos CDNA devolve None: quem chama mantém a emissão de antes (programa do gfx942 byte a byte).
    """
    from runtime.alvo_gpu import alvo as alvo_da_tabela, resolver_alvo
    gfx = alvo_da_tabela(alvo).gfx if alvo is not None else resolver_alvo().gfx
    return RECORTES.get(gfx)


def grid_do_recorte(alvo=None):
    """Grid persistente do programa estático do alvo (o que o recorte divide).

    @param alvo: nome do alvo ou None (resolvido)
    @return: int (AlvoGpu.grid_programa)
    """
    from runtime.alvo_gpu import alvo as alvo_da_tabela, resolver_alvo
    return (alvo_da_tabela(alvo) if alvo is not None else resolver_alvo()).grid_programa


def tarefas_por_onda(grid, ondas):
    """Tarefas de um nível recortado.

    @param grid: grid persistente (> 0)
    @param ondas: tarefas por CTA no nível (> 0)
    @return: int ondas x grid
    @throws ValueError: grid ou ondas não positivos
    """
    if type(grid) is not int or type(ondas) is not int or grid <= 0 or ondas <= 0:
        raise ValueError('Recorte exige grid e ondas inteiros positivos')
    return grid * ondas


def faixas_recorte(n, grid, *, ondas=1, alinhamento=16, fronteiras=()):
    """Faixas (coluna inicial, colunas) de N colunas em ondas x grid tarefas contíguas.

    Cada segmento entre fronteiras recebe tarefas na proporção dos seus tiles (maiores restos), com ao menos uma; dentro
    do segmento os tiles se dividem em partes que diferem em no máximo um tile. Quando o total de tiles é menor que as
    tarefas pedidas, cada tile vira uma tarefa (o nível fica abaixo do grid, sem tarefa vazia).

    @param n: colunas da saída
    @param grid: grid persistente
    @param ondas: tarefas por CTA no nível
    @param alinhamento: colunas por tile do corpo (toda faixa começa e, salvo a última do segmento, termina num múltiplo)
    @param fronteiras: colunas de corte obrigatório, crescentes, múltiplas do alinhamento, dentro de (0, n)
    @return: list de (coluna, colunas), em ordem de coluna, cobrindo [0, n) sem sobreposição
    @throws ValueError: parâmetros fora do contrato
    @llmdoc Função pura; a soma das colunas é n e o número de faixas é min(ondas x grid, tiles) quando todos os
        segmentos cabem (segmentos com menos tiles que a cota ficam com um tile por tarefa).
    """
    alvo_tarefas = tarefas_por_onda(grid, ondas)
    if type(n) is not int or n <= 0 or type(alinhamento) is not int or alinhamento <= 0:
        raise ValueError('Recorte exige n e alinhamento inteiros positivos')
    cortes = (0,) + tuple(fronteiras) + (n,)
    if any(type(x) is not int for x in fronteiras) or any(a >= b for a, b in zip(cortes, cortes[1:])) or any(
            x % alinhamento for x in fronteiras):
        raise ValueError('Fronteiras do recorte crescentes, dentro de (0, n) e alinhadas ao tile')
    segmentos = [(a, b, -(-(b - a) // alinhamento)) for a, b in zip(cortes, cortes[1:])]
    total = sum(t for _, _, t in segmentos)
    cota = min(alvo_tarefas, total)
    # Maiores restos com piso de uma tarefa por segmento.
    base = [max(1, cota * t // total) for _, _, t in segmentos]
    restos = sorted(range(len(segmentos)), key=lambda i: (-(cota * segmentos[i][2] % total), i))
    i = 0
    while sum(base) < cota:
        j = restos[i % len(restos)]
        if base[j] < segmentos[j][2]:
            base[j] += 1
        i += 1
    while sum(base) > cota:
        j = max(range(len(base)), key=lambda x: (base[x], -x))
        base[j] -= 1
    faixas = []
    for (a, b, tiles), partes in zip(segmentos, base):
        partes = min(partes, tiles)
        q, r = divmod(tiles, partes)
        col = a
        for p in range(partes):
            largura = min((q + (1 if p < r else 0)) * alinhamento, b - col)
            faixas.append((col, largura))
            col += largura
        if col != b:
            raise ValueError('Recorte não cobre o segmento [%d, %d)' % (a, b))
    return faixas
