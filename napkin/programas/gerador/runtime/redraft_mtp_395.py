"""Programa de re-draft causal: somente o prefixo que atualiza os quatro caches da QSA48.

Responsabilidades:
- emitir prólogo MTP e HC de atenção com as primitivas A16 existentes;
- manter QSA_PREPARAR e todos os seus ancestrais, sem atenção/MoE/cabeça de saída não consumida;
- preservar nomes dos estados e grupos cooperativos para ligação ao draft M1 existente.

@package napkin.programas.gerador.runtime
@llmdoc Descritores somente, sem GPU/Torch. M=comprometidos-1 no re-draft (1..3);
    a forma também admite lotes reais até oito e as formas largas (múltiplos de 8
    de 16 a 64) para preparar o draft do prefill. O prefill grande encadeia
    janelas no host, sem forma fictícia M8192. Forma larga M = 8k reproduz os bits
    de k janelas M8 seguidas: todos os corpos do prefixo são por linha (embedding,
    normas, soma, norma HC, preparar), por grupo de 4 linhas alinhado (FC CORPO 68)
    ou WMMA de M 5..64 com soma por elemento independente de M (GEMV da QSA e do
    HC); ver redraft_mtp.h. O plano por rodízio não usa custos nem produz
    estimativa de duração. A QSA existente calcula raw de linhas anteriores do
    mesmo lote pela entrada (arredondado a BF16 como o cache), não por stores
    concorrentes no cache.
"""
from dataclasses import replace

FORMAS_LARGAS_DRAFT_PREFILL = (16, 32, 64)  # formas largas padrão do draft-prefill (múltiplos de 8, teto M 64 da QSA)


def forma_redraft_valida(tokens):
    """Diz se M é forma exata do prefixo de estado: 1..8 ou múltiplo de 8 de 16 a 64.

    @param tokens: M pedido
    @return: bool
    @llmdoc Espelho de forma_draft_prefill_valida (host_win/redraft_mtp.h). Acima de 8 só múltiplos de 8: a janela
        larga substitui janelas M8 inteiras e alinhadas, nunca a cauda (1..7) nem a fronteira M1 do bloco.
    """
    return type(tokens) is int and (1 <= tokens <= 8 or (tokens % 8 == 0 and 16 <= tokens <= 64))


def _recortar_estados(grafo):
    """Retém todos os escritores de estado e seu fecho de dependências.

    @param grafo: grafo do prefixo draft e camada QSA emitida pelo owner
    @return: Grafo compacto, com FIM e grupos cooperativos preservados
    @throws ValueError: ausência dos quatro caches ou grupo cooperativo cortado
    @llmdoc Não reinfere dependências por spans: copia a ordenação dos owners.
        Nenhum cálculo após a preparação escreve estado na QSA W8A16 atual.
    """
    from grafo.descritores import Grafo, Modo, Opcode, Tarefa
    from grafo.validacao import validar
    estados = {b.id for b in grafo.buffers if b.categoria == 'estado'}
    sufixos = ('.k_cache', '.v_cache', '.raw_key_cache', '.compressed_key_cache')
    if len(estados) != 4 or any(not any(grafo.buffers[i].nome.endswith(s) for i in estados) for s in sufixos):
        raise ValueError('Re-draft exige exatamente os quatro caches QSA48')
    selecionadas = {t.id for t in grafo.tarefas
                    if any(a.buffer in estados and a.modo & Modo.GRAVAR for a in t.acessos)}
    pendentes = list(selecionadas)
    while pendentes:
        for dependencia in grafo.tarefas[pendentes.pop()].dependencias:
            if dependencia not in selecionadas:
                selecionadas.add(dependencia)
                pendentes.append(dependencia)
    for grupo in grafo.grupos_cooperativos:
        membros = {x.tarefa for x in grafo.grupos_cooperativos
                   if (x.chave, x.buffer, x.instancia) == (grupo.chave, grupo.buffer, grupo.instancia)}
        if membros & selecionadas and not membros <= selecionadas:
            raise ValueError('Recorte de re-draft cortaria grupo cooperativo')
    tarefas = [t for t in grafo.tarefas if t.id in selecionadas]
    usados = sorted({a.buffer for t in tarefas for a in t.acessos})
    mapa_buffers = {b: i for i, b in enumerate(usados)}
    mapa_tarefas = {t.id: i for i, t in enumerate(tarefas)}
    buffers = [replace(grafo.buffers[b], id=mapa_buffers[b]) for b in usados]
    novas = [replace(t, id=mapa_tarefas[t.id],
                     dependencias=tuple(mapa_tarefas[d] for d in t.dependencias),
                     acessos=tuple(replace(a, buffer=mapa_buffers[a.buffer]) for a in t.acessos))
             for t in tarefas]
    novas.append(Tarefa(len(novas), 'fim', Opcode.FIM, dependencias=tuple(range(len(novas)))))
    grupos = tuple(replace(g, tarefa=mapa_tarefas[g.tarefa], buffer=mapa_buffers[g.buffer])
                   for g in grafo.grupos_cooperativos if g.tarefa in selecionadas)
    resultado = Grafo(buffers, novas, {**grafo.metadados, 'somente_estados_draft': True}, grupos)
    validar(resultado)
    return resultado


def gerar_redraft_mtp(*, tokens, contexto):
    """Emite lote real de tokens/hiddens target para sobrescrever o KV especulativo.

    @param tokens: M real (1..8 ou múltiplo de 8 de 16 a 64), sem padding; re-draft MTP3 usa somente 1..3
    @param contexto: capacidade física igual à do draft M1, incluindo reserva RoPE
    @return: Grafo do prefixo de estado com entradas e estados nomeados pelo owner
    @throws ValueError: alvo errado, forma fora de forma_redraft_valida ou contrato recusado pelo owner
    @llmdoc Entrada target.greedy I32[M] e model.hyper_connection_mixer.hyper_input
        F32[M,10240] são externas readonly. Comprimentos da QSA são posições antes
        de ROPE_DESLOCAMENTO=1. A tabela deve ser idêntica à do draft M1. A CPU
        apenas emite descritores. Não computa estado nem estima ganho. Com M > 8 o
        fc_hidden (4M linhas) sai em fatias de 32 linhas (emitir_fc_draft_w8a16).
    """
    from runtime.programa_estatico_alvo import _exportar_alvo
    _exportar_alvo('gfx1151')
    if not forma_redraft_valida(tokens):
        raise ValueError('Re-draft exige M real 1..8 ou múltiplo de 8 de 16 a 64, sem padding')
    if type(contexto) is not int or contexto <= tokens:
        raise ValueError('Re-draft exige capacidade física inteira maior que M')
    from grafo.descritores import Construtor, Grafo
    from runtime import saida_composta_u6_mi300 as saida
    from runtime.draft_mtp_a16_395 import _pesos_mtp, HC_ATENCAO, CAMADA_MTP, LARGURA, HIDDEN, RAMOS
    from runtime.norma_hc_atom_mi300 import (HC395_LINHAS_DOWN, emitir_mix_hc_w8a16_395,
                                           emitir_norma_hc_w8a16_395)
    from runtime.passo_composto_r33_mi300 import _ConstrutorPassada
    from runtime.qsa_composto_u4_mi300 import (_emitir_camada_qsa_w8a16_395,
                                              controles_qsa_w8a16_395, plano_qsa_w8a16_395)
    construtor = Construtor()
    ids = construtor.buffer('target.greedy', (tokens,), 'i32', 'entrada')
    hidden = construtor.buffer('model.hyper_connection_mixer.hyper_input', (tokens, LARGURA), 'f32', 'entrada')
    pesos = _pesos_mtp(construtor)
    passada = _ConstrutorPassada(construtor, 'draft::d1::', instancia=1)
    embedding_peso = construtor.buffer('model.embed_tokens.weight', (saida.VOCAB, HIDDEN), 'fp8', 'peso')
    embedding_escala = construtor.buffer('model.embed_tokens.weight_scale', (saida.VOCAB,), 'f32', 'peso')
    embedding = passada.buffer('mtp.embedding', (tokens, HIDDEN), 'f32', 'intermediario')
    saida.emitir_embedding(passada, 'mtp.embedding', ids, embedding_peso, embedding,
                          m=tokens, hc=1, escala=embedding_escala)
    normado_embedding = passada.buffer('mtp.pre_fc_norm_embedding.saida', (tokens, HIDDEN), 'bf16', 'intermediario')
    saida.emitir_norma_draft(passada, 'mtp.pre_fc_norm_embedding', embedding, pesos['pre_fc_norm_embedding'],
                            normado_embedding, linhas=tokens, largura=HIDDEN)
    projetado_embedding = passada.buffer('mtp.fc_embedding.saida', (tokens, HIDDEN), 'f32', 'intermediario')
    saida.emitir_fc_draft_w8a16(passada, 'mtp.fc_embedding', normado_embedding,
                              pesos['fc_embedding'], pesos['fc_embedding.escala'], projetado_embedding, linhas=tokens)
    normado_hidden = passada.buffer('mtp.pre_fc_norm_hidden.saida', (tokens, LARGURA), 'bf16', 'intermediario')
    saida.emitir_norma_draft(passada, 'mtp.pre_fc_norm_hidden', hidden, pesos['pre_fc_norm_hidden'],
                            normado_hidden, linhas=tokens, largura=LARGURA)
    projetado_hidden = passada.buffer('mtp.fc_hidden.saida', (RAMOS*tokens, HIDDEN), 'f32', 'intermediario')
    saida.emitir_fc_draft_w8a16(passada, 'mtp.fc_hidden', normado_hidden,
                              pesos['fc_hidden'], pesos['fc_hidden.escala'], projetado_hidden, linhas=RAMOS*tokens)
    residuo = passada.buffer(HC_ATENCAO+'.hyper_input', (tokens, LARGURA), 'f32', 'intermediario')
    saida.emitir_fusao(passada, 'mtp.fundir', projetado_hidden, projetado_embedding, residuo, linhas=tokens)
    normado = passada.buffer(HC_ATENCAO+'.hc_norm.saida', (tokens, LARGURA), 'bf16', 'intermediario')
    modulo = pesos[HC_ATENCAO]
    emitir_norma_hc_w8a16_395(passada, HC_ATENCAO+'.hc_norm', residuo, modulo['norma'], normado, tokens=tokens)
    silu = passada.buffer(HC_ATENCAO+'.scaled_silu.saida', (tokens, HC395_LINHAS_DOWN), 'bf16', 'intermediario')
    inject = passada.buffer(HC_ATENCAO+'.block_inject.raw', (tokens, RAMOS), 'f32', 'intermediario')
    misturado = passada.buffer(HC_ATENCAO+'.mix.saida', (tokens, HIDDEN), 'bf16', 'intermediario')
    emitir_mix_hc_w8a16_395(passada, HC_ATENCAO, normado, modulo['down'], modulo['s_down'], silu,
                           inject, modulo['up'], modulo['s_up'], misturado, tokens=tokens)
    plano_qsa = plano_qsa_w8a16_395(requests=1, tokens_request=tokens, contexto=contexto, rope_deslocamento=1)
    tabela = controles_qsa_w8a16_395(construtor, 'target', plano_qsa)['tabela']
    comprimentos = passada.buffer('qsa_w8a16.comprimentos', (tokens,), 'i32', 'entrada')
    bloco = passada.buffer(HC_ATENCAO+'.bloco.saida', (tokens, HIDDEN), 'f32', 'intermediario')
    _emitir_camada_qsa_w8a16_395(passada, CAMADA_MTP+'.self_attn', misturado, bloco, plano_qsa,
                               {'comprimentos': comprimentos, 'tabela': tabela})
    grafo = Grafo(construtor.buffers, construtor.tarefas,
                  {'programa': 'redraft-mtp', 'alvo': 'gfx1151', 'M': tokens,
                   'contexto': contexto, 'deslocamento_rope': 1}, construtor.grupos_cooperativos)
    return _recortar_estados(grafo)


def planejar_redraft_mtp(grafo, *, grid=None):
    """Atribui todas as tarefas reais por nível e rodízio, sem modelo de tempo.

    @param grafo: prefixo de estado emitido por gerar_redraft_mtp (M1..M8 ou forma larga)
    @param grid: número de CTAs residentes; None usa grid_programa do gfx1151
    @return: Plano de produção conferido, com estimado_us=None
    @throws ValueError: programa, forma ou grid fora do contrato
    @llmdoc Usa o planejador de produção existente, com atribuição explícita
        rodizio. Não consulta custos_395, não preenche M2/M3 em tabelas legadas
        e não transforma contagem de tarefas em duração. A ordem global por
        níveis preserva pais antes das filhas e os grupos cooperativos do owner.
        A atribuição das tarefas aos CTAs não muda bits: cada tarefa do prefixo
        calcula só as suas saídas, sem atômicos nem soma entre tarefas.
    """
    from runtime.alvo_gpu import alvo
    from runtime.cadeia_estatica_mi300 import Plano, selecionar, FAMILIAS
    from runtime.cadeia_producao_serving_mi300 import leque_producao
    if (grafo.metadados.get('programa') != 'redraft-mtp' or
            grafo.metadados.get('alvo') != 'gfx1151' or
            not forma_redraft_valida(grafo.metadados.get('M')) or
            grafo.metadados.get('somente_estados_draft') is not True):
        raise ValueError('Planejamento exige prefixo real de estado draft (M1..M8 ou forma larga)/gfx1151')
    if grid is None:
        grid = alvo('gfx1151').grid_programa
    if type(grid) is not int or grid < 1:
        raise ValueError('Grid de re-draft deve ser inteiro positivo')
    selecionadas = selecionar(grafo, FAMILIAS['producao'][0], (0, 0), familia='producao')
    plano = Plano(grafo, selecionadas, grid, ctas=grid, familia='producao',
                  atribuicao='rodizio', leque=leque_producao(env={}, modelo='target'),
                  viva_cedo=True, xcds=1)
    plano.conferir()
    return plano


def gravar_redraft_mtp(destino, *, contexto, formas=(1, 2, 3, 4, 5, 6, 7, 8) + FORMAS_LARGAS_DRAFT_PREFILL, grid=None):
    """Exporta MKG1, manifesto e plano real para re-draft e prefill em microjanelas.

    @param destino: diretório de artefatos fora do repositório
    @param contexto: capacidade física idêntica à do draft M1 integrado
    @param formas: tamanhos reais das janelas, sem padding (1..8 ou FORMAS_LARGAS_DRAFT_PREFILL e outros múltiplos de
        8 até 64); os arquivos saem como redraft-m<M>.mkg1/.tsv, o nome que o host carrega
    @param grid: grid explícito ou grid_programa do alvo
    @return: lista de recibos de exportação, sem qualquer campo de tempo estimado
    @throws ValueError: destino dentro do repositório, forma repetida ou inválida
    @llmdoc Reutiliza gravar do programa estático para manter o ABI de NPZ/MKG1/TSV.
        Nenhum peso é lido e nenhum kernel executado. Os recibos descrevem
        atribuição por rodízio sem custo, não desempenho previsto ou medido.
    """
    from pathlib import Path
    from runtime.programa_estatico_alvo import gravar
    pasta = Path(destino).resolve()
    raiz = Path(__file__).resolve().parents[1]
    if pasta == raiz or raiz in pasta.parents:
        raise ValueError('Artefatos do re-draft devem ficar fora do repositório')
    formas = tuple(formas)
    if not formas or len(set(formas)) != len(formas) or not all(forma_redraft_valida(m) for m in formas):
        raise ValueError('Formas reais únicas de re-draft devem estar em 1..8 ou ser múltiplos de 8 de 16 a 64')
    recibos = []
    for quantidade in formas:
        grafo = gerar_redraft_mtp(tokens=quantidade, contexto=contexto)
        plano = planejar_redraft_mtp(grafo, grid=grid)
        recibos.append(dict(forma=quantidade, contexto=contexto, grid=plano.grid,
                           tarefas=plano.n, atribuicao='rodizio', usa_custos=False,
                           **gravar(grafo, plano, pasta / ('redraft-m%d' % quantidade), manifesto=True)))
    return recibos
