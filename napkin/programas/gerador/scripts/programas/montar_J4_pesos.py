"""Monta, a partir do J4 concatenado de produção, o J4 intercalado por vaga com a forma por vagas (proposta 2) ou com a
base comum da cabeça podada (proposta 3), e prova offline a montagem (LOTE-PESOS-P2-P3, 02/12/2026).

Responsabilidades:
- ler o B1 e o J4 de produção (leitor e escritor auditados do mkg1_lote.py da LOTE-MOE-M8) e reconstruir o mapa de
  buffers de cada vaga com o mapear_buffers do justapor_mkg1.py da FRENTE-LOTE, exigindo o manifesto do J4 igual ao
  que ele dá e cada tarefa do J4 igual à tarefa B1 da vaga (ordem concatenada: vaga k, tarefa t no id k·(n − 1) + t);
- emitir as tarefas na ordem intercalada (para cada id B1 t, as quatro cópias v0.t, v1.t, v2.t, v3.t), com o FIM no
  fim, e:
  * modo `vagas` (P2): no lugar das quatro cópias de cada GEMV denso com M = 4 das famílias pedidas (GDN in_proj e
    out_proj, CORPO 4; QSA entrada e o_proj, CORPO 37; HC down+inject, down final e up+mistura, CORPO 2), uma tarefa só
    com os quatro blocos de acessos B1, um por vaga, na ordem das vagas (a forma por vagas de gdn_densa_w8a16.h e
    qsahc_w8a16.h); dependências = união das dependências das quatro cópias; as filhas passam a depender dela;
  * modo `podada` (P3, desenho D1): nas cópias das vagas 1..3 das tarefas da cabeça podada (CORPO 61) da forma 69760
    cujas linhas ficam todas abaixo de 65536 (faixas 0..159), os acessos ao peso, à escala e ao mapa da cabeça podada
    passam a ler os bancos da vaga 0, com o mesmo início e a mesma quantidade;
- reconferir o resultado relendo o MKG1 escrito, tarefa por tarefa, contra o B1 e o mapa de buffers: a ordem, as
  palavras, os parâmetros, os acessos e as dependências são recalculados do B1, mas QUAIS tarefas entram na forma por
  vagas e QUAIS faixas valem como base comum vêm das mesmas regras da montagem (classe_por_vagas, podada_base e a troca
  de nome sem o prefixo `lote<k>.`), então a reconferência prova a serialização e a montagem dessas regras, não as
  regras; a forma por vagas é recusada pelo contrato do device se não casar; emular o programa estático do HOST
  (níveis, pais por tarefa, leques largos, regra "pai com id menor" e "produtora em dois conjuntos largos") e contar as
  entradas da pré-carga do down do HC;
- gravar o MKG1, o TSV (os mesmos bytes do TSV do J4 de produção) e o laudo JSON.

Uso: python3 -I -B montar_J4_pesos.py --raiz-gerador <árvore do gerador> --b1 <prefixo B1> --j4 <prefixo J4 produção>
     --saida <prefixo novo> --modo vagas|podada|intercalado [--familias gdn,qsa,hc] --laudo <laudo.json>

O mkg1_lote.py e o justapor_mkg1.py vêm desta pasta, e as formas por vagas e da cabeça podada saem das dimensões do
modelo (modelo/dimensoes_modelo.py).

@package napkin.programas.gerador.scripts.programas
@llmdoc Sem GPU, sem Windows e sem estimativa. O modo `intercalado` só reordena (a mesma ordem da proposta 1, aqui
    derivada do J4 de produção e não do justapor) e serve de controle. As posições das palavras da tarefa são as de
    mkg1_lote.py (0 id, 1 opcode, 5 início, 6 quantidade, 14..19 flops, lidos e gravados em pares); a tarefa por vagas
    leva as palavras da cópia da vaga 0 com flops, lidos e gravados somados das quatro (o HOST não lê esses campos).
    Os ids das tarefas de uma vaga continuam crescentes na mesma ordem relativa do B1, e todo pai tem id B1 menor: a
    ordem intercalada mantém "todo pai tem id menor" (programa_estatico_host.h) e "ids topológicos"
    (admissao_composta.h).
"""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parents[1]))
from modelo.dimensoes_modelo import dimensao  # noqa: E402

VAGAS = 4
OPCODE_GEMM, OPCODE_MOE_ROTEAR, OPCODE_MOE_REDUZIR, OPCODE_FIM = 3, 21, 23, 29
PARAM_M, PARAM_N, PARAM_K, PARAM_CORPO = 1, 2, 3, 51
OCULTO, HC_LARGURA, HC_POSTO = dimensao('OCULTO'), dimensao('HC_LARGURA'), dimensao('HC_POSTO')
HC_LINHAS_BAIXO, VOCABULARIO = dimensao('HC_LINHAS_BAIXO'), dimensao('VOCABULARIO')
# Formas (CORPO, N, K) -> (família, acessos do bloco B1 com M = 4): as da forma por vagas do device (GDN in_proj e
# out_proj, QSA entrada e o_proj, HC down+inject, down final e up+mistura, lm_head B7.2).
FORMAS_POR_VAGAS = {
    (4, dimensao('GDN_LINHAS_ENTRADA'), OCULTO): ('gdn', 7), (4, OCULTO, dimensao('GDN_DIM_V')): ('gdn', 7),
    (37, dimensao('ATENCAO_LINHAS_ENTRADA'), OCULTO): ('qsa', 7), (37, OCULTO, dimensao('ATENCAO_DIM')): ('qsa', 7),
    (2, HC_LINHAS_BAIXO, HC_LARGURA): ('hc', 7), (2, HC_POSTO, HC_LARGURA): ('hc', 7),
    (2, HC_LARGURA, HC_POSTO): ('hc', 8),
    (61, VOCABULARIO, OCULTO): ('lm_head', 15),
    (68, OCULTO, OCULTO): ('fc_draft', 7),
}
# Cabeça podada dos drafts unidos: forma 69760 (171 faixas), base comum = linhas 0..65535 (faixas 0..159). Só nessa
# forma as linhas abaixo de 65536 são iguais em todas as vagas; na 36992 (draft_selecao_texto=sim) a cauda guiada pelo
# prompt de cada vaga começa em 32768.
CORPO_PODADA, N_PODADA_BASE, LINHAS_BASE_PODADA, K_PODADA = 61, 69760, 65536, OCULTO
NOMES_PODADA = ('global.draft.cabeca_podada.peso', 'global.draft.cabeca_podada.escala',
                'global.draft.cabeca_podada.mapa')
# Programa estático do HOST (native/gfx1151/calibracao.h:84 e :147-149 da árvore da ff9781e7): pais por bandeira,
# produtoras por contador de grupo ((1 << GRUPO_K_BITS) − 1, GRUPO_K_BITS = 10) e contadores.
PAIS_MAXIMOS, GRUPO_K_MAXIMO, CONTADORES_MAXIMOS = 1024, (1 << 10) - 1, 1 << 16


def u64(lo, hi):
    """@param lo: palavra baixa @param hi: palavra alta @return: int de 64 bits"""
    return lo | (hi << 32)


def importar():
    """Módulos centrais desta pasta: mkg1_lote (origem LOTE-MOE-M8) e justapor_mkg1 (origem FRENTE-LOTE, versão P1).

    @return: (mkg1_lote, justapor_mkg1)
    @throws ModuleNotFoundError: módulo ausente na pasta
    @llmdoc O mapear_buffers do justapor_mkg1 da P1 é o da FRENTE-LOTE sem mudança (a P1 só acrescentou a ordem).
    """
    if str(PASTA) not in sys.path:
        sys.path.insert(0, str(PASTA))
    import mkg1_lote
    import justapor_mkg1
    return mkg1_lote, justapor_mkg1


def classe_por_vagas(prog, i, familias):
    """Família e tamanho do bloco da tarefa B1 i se ela entra na forma por vagas, senão None.

    @param prog: Programa B1
    @param i: tarefa
    @param familias: conjunto de famílias pedidas (gdn, qsa, hc, lm_head, podada_vagas, roteador, fc_draft)
    @return: (família, bloco) ou None
    @throws ValueError: tarefa B1 com forma esperada mas acessos/dtype divergentes
    """
    t = prog.tarefas[i]
    m = prog.parametro(i, PARAM_M)
    if t[1] == OPCODE_MOE_ROTEAR:
        if 'roteador' in familias and prog.parametro(i, PARAM_CORPO) == 40 and m == 4:
            if len(prog.acessos[i]) != 7 or prog.manifesto[prog.acessos[i][1][0]][2] != 'bf16':
                raise ValueError('tarefa B1 %d do roteador fora do bloco esperado (7 acessos bf16)' % i)
            return ('roteador', 7)
        return None
    if t[1] == OPCODE_MOE_REDUZIR:
        if 'moe_vagas' in familias and prog.parametro(i, PARAM_CORPO) == 46 and m == 4:
            if len(prog.acessos[i]) != 3 or prog.manifesto[prog.acessos[i][0][0]][2] != 'i32':
                raise ValueError('tarefa B1 %d do moe combinar fora do bloco esperado (3 acessos i32)' % i)
            return ('moe_comb', 3)
        return None
    if t[1] != OPCODE_GEMM:
        return None
    if m == 4 and 'moe_vagas' in familias:
        corpo = prog.parametro(i, PARAM_CORPO)
        if corpo == 43:
            if len(prog.acessos[i]) != 7 or prog.manifesto[prog.acessos[i][1][0]][2] != 'i32' or \
                    prog.manifesto[prog.acessos[i][3][0]][2] != 'fp8':
                raise ValueError('tarefa B1 %d do moe gate_up fora do bloco esperado (7 acessos)' % i)
            return ('moe_gu', 7)
        if corpo == 45:
            if len(prog.acessos[i]) != 5 or prog.manifesto[prog.acessos[i][0][0]][2] != 'i32' or \
                    prog.manifesto[prog.acessos[i][3][0]][2] != 'fp8':
                raise ValueError('tarefa B1 %d do moe down fora do bloco esperado (5 acessos)' % i)
            return ('moe_down', 5)
    if m == 1 and 'podada_vagas' in familias and podada_base(prog, i):
        if len(prog.acessos[i]) != 7 or prog.manifesto[prog.acessos[i][1][0]][2] != 'fp8':
            raise ValueError('tarefa B1 %d da podada fora do bloco esperado (7 acessos fp8)' % i)
        return ('podada_vagas', 7)
    if m == 1 and 'fc_draft' in familias and prog.parametro(i, PARAM_CORPO) == 68 and \
            prog.parametro(i, PARAM_N) == OCULTO and prog.parametro(i, PARAM_K) == OCULTO:
        if len(prog.acessos[i]) != 4 or prog.manifesto[prog.acessos[i][1][0]][2] != 'fp8':
            raise ValueError('tarefa B1 %d do fc_draft M=1 fora do bloco esperado (4 acessos fp8)' % i)
        return ('fc_draft', 4)
    if m != 4:
        return None
    chave = (prog.parametro(i, PARAM_CORPO), prog.parametro(i, PARAM_N), prog.parametro(i, PARAM_K))
    forma = FORMAS_POR_VAGAS.get(chave)
    if not forma or forma[0] not in familias:
        return None
    if len(prog.acessos[i]) != forma[1] or prog.manifesto[prog.acessos[i][1][0]][2] != 'fp8':
        raise ValueError('tarefa B1 %d com a forma %r fora do bloco esperado' % (i, chave))
    return forma


def podada_base(prog, i):
    """A tarefa B1 i é uma faixa da cabeça podada da forma 69760 toda dentro da base comum (linhas < 65536)?

    @param prog: Programa B1
    @param i: tarefa
    @return: bool (False em qualquer outra forma da podada: a 36992 tem a cauda de cada vaga abaixo de 65536)
    @throws ValueError: faixa da podada que cruza a borda 65536 (o leiaute 448/384 não deixa)
    """
    t = prog.tarefas[i]
    if (prog.parametro(i, PARAM_CORPO) != CORPO_PODADA or t[1] != OPCODE_GEMM or
            prog.parametro(i, PARAM_N) != N_PODADA_BASE):
        return False
    nomes = [prog.manifesto[a[0]][1] for a in prog.acessos[i]]
    if NOMES_PODADA[0] not in nomes:
        return False
    if t[5] < LINHAS_BASE_PODADA < t[5] + t[6]:
        raise ValueError('faixa da cabeça podada cruza a borda 65536: tarefa %d' % i)
    return t[5] + t[6] <= LINHAS_BASE_PODADA


def conferir_j4(b1, j4, mapas, linhas):
    """Exige o J4 de produção = justaposição concatenada das quatro cópias do B1.

    @param b1: Programa B1 @param j4: Programa J4 @param mapas: id B1 -> id J4 por vaga @param linhas: manifesto esperado
    @return: int n (tarefas do B1)
    @throws ValueError: manifesto, contagem, palavra, acesso, parâmetro ou dependência divergente
    """
    if [list(x) for x in j4.manifesto] != [list(x) for x in linhas]:
        raise ValueError('manifesto do J4 diferente do mapear_buffers das quatro cópias')
    n = len(b1.tarefas)
    if len(j4.tarefas) != VAGAS * (n - 1) + 1:
        raise ValueError('J4 com %d tarefas, esperado %d' % (len(j4.tarefas), VAGAS * (n - 1) + 1))
    for k in range(VAGAS):
        for t in range(n - 1):
            g = k * (n - 1) + t
            a, b = j4.tarefas[g], b1.tarefas[t]
            if a[0] != g or list(a[1:7]) != list(b[1:7]) or list(a[13:]) != list(b[13:]):
                raise ValueError('palavras da tarefa J4 %d diferentes do B1 %d' % (g, t))
            if j4.parametros[g] != b1.parametros[t]:
                raise ValueError('parâmetros da tarefa J4 %d diferentes do B1 %d' % (g, t))
            if [list(x) for x in j4.acessos[g]] != [[mapas[k][x[0]]] + list(x[1:]) for x in b1.acessos[t]]:
                raise ValueError('acessos da tarefa J4 %d diferentes do B1 %d remapeado' % (g, t))
            if list(j4.deps[g]) != [d + k * (n - 1) for d in b1.deps[t]]:
                raise ValueError('dependências da tarefa J4 %d diferentes do B1 %d deslocado' % (g, t))
    return n


def montar(b1, j4, mapas, n, modo, familias):
    """Emite as tarefas na ordem intercalada, com a forma por vagas ou a base da podada.

    @param b1: Programa B1 @param j4: Programa J4 @param mapas: mapas por vaga @param n: tarefas do B1
    @param modo: 'vagas', 'podada' ou 'intercalado' @param familias: famílias da forma por vagas
    @return: (tarefas, deps, acessos, parametros, resumo)
    @throws ValueError: cópia com peso divergente ou dependência para frente
    """
    nomes = {x[1]: int(x[0]) for x in j4.manifesto}
    tarefas, deps, acessos, parametros = [], [], [], []
    novo = {}  # id J4 -> id novo
    resumo = {'tarefas_por_vagas': 0, 'por_familia': {}, 'podada_remapeadas': 0, 'acessos_podada_remapeados': 0}
    for t in range(n - 1):
        copias = [k * (n - 1) + t for k in range(VAGAS)]
        forma = classe_por_vagas(b1, t, familias) if modo == 'vagas' else None
        if forma:
            pesos = {(tuple(j4.acessos[g][1]), tuple(j4.acessos[g][2])) for g in copias}
            if len(pesos) != 1:
                raise ValueError('cópias da tarefa B1 %d com peso ou escala diferentes' % t)
            i = len(tarefas)
            palavras = list(j4.tarefas[copias[0]])
            for par in (14, 16, 18):
                total = sum(u64(j4.tarefas[g][par], j4.tarefas[g][par + 1]) for g in copias)
                palavras[par], palavras[par + 1] = total & 0xffffffff, total >> 32
            palavras[0] = i
            tarefas.append(palavras)
            d = sorted({novo[x] for g in copias for x in j4.deps[g]})
            deps.append(d)
            acessos.append([list(a) for g in copias for a in j4.acessos[g]])
            parametros.append([list(p) for p in j4.parametros[copias[0]]])
            for g in copias:
                novo[g] = i
            resumo['tarefas_por_vagas'] += 1
            resumo['por_familia'][forma[0]] = resumo['por_familia'].get(forma[0], 0) + 1
            continue
        remapear = modo == 'podada' and podada_base(b1, t)
        for k, g in enumerate(copias):
            i = len(tarefas)
            palavras = list(j4.tarefas[g])
            palavras[0] = i
            tarefas.append(palavras)
            d = sorted({novo[x] for x in j4.deps[g]})
            deps.append(d)
            lista = [list(a) for a in j4.acessos[g]]
            if remapear and k:
                for a in lista:
                    nome = j4.manifesto[a[0]][1]
                    prefixo = 'lote%d.' % k
                    if nome.startswith(prefixo) and nome[len(prefixo):] in NOMES_PODADA:
                        a[0] = nomes[nome[len(prefixo):]]
                        resumo['acessos_podada_remapeados'] += 1
                resumo['podada_remapeadas'] += 1
            acessos.append(lista)
            parametros.append([list(p) for p in j4.parametros[g]])
            novo[g] = i
    fim = len(j4.tarefas) - 1
    i = len(tarefas)
    palavras = list(j4.tarefas[fim])
    palavras[0] = i
    tarefas.append(palavras)
    deps.append(sorted({novo[x] for x in j4.deps[fim]}))
    acessos.append([list(a) for a in j4.acessos[fim]])
    parametros.append([list(p) for p in j4.parametros[fim]])
    for i, d in enumerate(deps):
        if any(x >= i for x in d):
            raise ValueError('dependência para frente na tarefa nova %d' % i)
    return tarefas, deps, acessos, parametros, resumo


def montar_do_b1(b1, mapas, manifesto, vagas, modo, familias):
    """Emite o programa Jn (vagas = 2, 3 ou 4) direto do B1, intercalado, com forma por vagas e/ou base podada.

    @param b1: Programa B1
    @param mapas: lista de V mapas id B1 -> id Jn (saída de mapear_buffers)
    @param manifesto: linhas do manifesto TSV do Jn
    @param vagas: número de vagas V (2, 3 ou 4)
    @param modo: 'vagas', 'podada' ou 'intercalado'
    @param familias: famílias da forma por vagas (gdn, qsa, hc, lm_head, podada_vagas)
    @return: (tarefas, deps, acessos, parametros, resumo)
    @throws ValueError: peso/escala divergentes ou dependência para frente
    @llmdoc Equivalente a montar() sobre a justaposição concatenada do B1 sem precisar materializar o Jn concatenado;
        com podada_vagas, remapeia os bancos da base comum (peso/escala/mapa) das vagas 1..V-1 para a vaga 0 antes de
        fundir os V blocos numa única tarefa CORPO 61.
    """
    nomes = {x[1]: int(x[0]) for x in manifesto}
    n = len(b1.tarefas)
    tarefas, deps, acessos, parametros = [], [], [], []
    novo = {}  # (vaga, id B1) -> id novo
    resumo = {'tarefas_por_vagas': 0, 'por_familia': {}, 'podada_remapeadas': 0, 'acessos_podada_remapeados': 0}

    def remapear_acessos(k, t_idx, remap_podada):
        lista = [[mapas[k][a[0]]] + list(a[1:]) for a in b1.acessos[t_idx]]
        if remap_podada and k:
            prefixo = 'lote%d.' % k
            for a in lista:
                nome = manifesto[a[0]][1]
                if nome.startswith(prefixo) and nome[len(prefixo):] in NOMES_PODADA:
                    a[0] = nomes[nome[len(prefixo):]]
                    resumo['acessos_podada_remapeados'] += 1
            resumo['podada_remapeadas'] += 1
        return lista

    for t in range(n - 1):
        forma = classe_por_vagas(b1, t, familias) if modo == 'vagas' else None
        if forma:
            eh_podada = forma[0] == 'podada_vagas'
            blocos = [remapear_acessos(k, t, eh_podada) for k in range(vagas)]
            if forma[0] == 'moe_gu':
                pesos = {(tuple(bl[2]), tuple(bl[3]), tuple(bl[4]), tuple(bl[5])) for bl in blocos}
            elif forma[0] == 'moe_down':
                pesos = {(tuple(bl[2]), tuple(bl[3])) for bl in blocos}
            elif forma[0] == 'moe_comb':
                pesos = {()}
            else:
                pesos = {(tuple(bl[1]), tuple(bl[2]), tuple(bl[6]) if eh_podada else ()) for bl in blocos}
            if len(pesos) != 1:
                raise ValueError('cópias da tarefa B1 %d com peso, escala ou mapa diferentes' % t)
            i = len(tarefas)
            palavras = list(b1.tarefas[t])
            for par in (14, 16, 18):
                total = vagas * u64(b1.tarefas[t][par], b1.tarefas[t][par + 1])
                palavras[par], palavras[par + 1] = total & 0xffffffff, total >> 32
            palavras[0] = i
            tarefas.append(palavras)
            d = sorted({novo[(k, x)] for k in range(vagas) for x in b1.deps[t]})
            deps.append(d)
            acessos.append([a for bl in blocos for a in bl])
            parametros.append([list(p) for p in b1.parametros[t]])
            for k in range(vagas):
                novo[(k, t)] = i
            resumo['tarefas_por_vagas'] += 1
            resumo['por_familia'][forma[0]] = resumo['por_familia'].get(forma[0], 0) + 1
            continue
        remapear = modo == 'podada' and podada_base(b1, t)
        for k in range(vagas):
            i = len(tarefas)
            palavras = list(b1.tarefas[t])
            palavras[0] = i
            tarefas.append(palavras)
            deps.append(sorted({novo[(k, x)] for x in b1.deps[t]}))
            acessos.append(remapear_acessos(k, t, remapear))
            parametros.append([list(p) for p in b1.parametros[t]])
            novo[(k, t)] = i
    fim = n - 1
    i = len(tarefas)
    palavras = list(b1.tarefas[fim])
    palavras[0] = i
    tarefas.append(palavras)
    deps.append(sorted({novo[(k, x)] for k in range(vagas) for x in b1.deps[fim]}))
    acessos.append([list(a) for a in b1.acessos[fim]])
    parametros.append([list(p) for p in b1.parametros[fim]])
    for i, d in enumerate(deps):
        if any(x >= i for x in d):
            raise ValueError('dependência para frente na tarefa nova %d' % i)
    return tarefas, deps, acessos, parametros, resumo


def reconferir(b1, saida, mapas, n, modo, familias, vagas=VAGAS):
    """Relê o programa escrito e confere cada tarefa contra o B1 e os mapas de buffers (mesmas regras de seleção).

    @param b1: Programa B1 @param saida: Programa relido @param mapas: mapas por vaga @param n: tarefas do B1
    @param modo: modo da montagem @param familias: famílias da forma por vagas @param vagas: número de vagas V
    @return: dict com as contagens conferidas
    @throws ValueError: qualquer tarefa fora da regra
    @llmdoc Recalcula do zero a origem (vaga, id B1) de cada tarefa nova pela ordem intercalada e confere palavras,
        parâmetros, acessos (bloco a bloco na forma por vagas) e dependências (o conjunto de origens das dependências
        tem de ser o das dependências B1 de cada vaga, com as tarefas por vagas valendo pelas V vagas).
    """
    nomes = {x[1]: int(x[0]) for x in saida.manifesto}
    origem = []  # id novo -> lista de (vaga, id B1)
    for t in range(n - 1):
        if modo == 'vagas' and classe_por_vagas(b1, t, familias):
            origem.append([(k, t) for k in range(vagas)])
        else:
            origem.extend([[(k, t)] for k in range(vagas)])
    origem.append([('fim', n - 1)])
    if len(origem) != len(saida.tarefas):
        raise ValueError('contagem de tarefas relida %d diferente da esperada %d' % (len(saida.tarefas), len(origem)))
    de_origem = {}
    for i, o in enumerate(origem):
        for par in o:
            de_origem[par] = i
    conferidas = {'copias': 0, 'por_vagas': 0, 'blocos': 0, 'acessos_podada_vaga0': 0}
    for i, o in enumerate(origem):
        tw = saida.tarefas[i]
        if tw[0] != i:
            raise ValueError('id %d fora de posição' % i)
        if o[0][0] == 'fim':
            if tw[1] != OPCODE_FIM or saida.acessos[i]:
                raise ValueError('última tarefa não é FIM sem acessos')
            continue
        t = o[0][1]
        b = b1.tarefas[t]
        if list(tw[1:7]) != list(b[1:7]) or list(tw[20:]) != list(b[20:]) or tw[13] != b[13]:
            raise ValueError('palavras da tarefa %d diferentes do B1 %d' % (i, t))
        for par in (14, 16, 18):
            if u64(tw[par], tw[par + 1]) != len(o) * u64(b[par], b[par + 1]):
                raise ValueError('flops, lidos ou gravados da tarefa %d diferentes de %d vezes o B1 %d' % (i, len(o), t))
        if saida.parametros[i] != b1.parametros[t]:
            raise ValueError('parâmetros da tarefa %d diferentes do B1 %d' % (i, t))
        esperados = []
        remap_podada = (modo == 'podada' or (modo == 'vagas' and 'podada_vagas' in familias)) and podada_base(b1, t)
        for k, _ in o:
            bloco = [[mapas[k][x[0]]] + list(x[1:]) for x in b1.acessos[t]]
            if remap_podada and k:
                for a in bloco:
                    nome = saida.manifesto[a[0]][1]
                    prefixo = 'lote%d.' % k
                    if nome.startswith(prefixo) and nome[len(prefixo):] in NOMES_PODADA:
                        a[0] = nomes[nome[len(prefixo):]]
                        conferidas['acessos_podada_vaga0'] += 1
            esperados.extend(bloco)
        if [list(x) for x in saida.acessos[i]] != esperados:
            raise ValueError('acessos da tarefa %d diferentes dos blocos B1 remapeados' % i)
        deps_esperadas = sorted({de_origem[(k, d)] for k, _ in o for d in b1.deps[t]})
        if list(saida.deps[i]) != deps_esperadas:
            raise ValueError('dependências da tarefa %d diferentes das do B1' % i)
        if len(o) > 1:
            conferidas['por_vagas'] += 1
            conferidas['blocos'] += len(o)
        else:
            conferidas['copias'] += 1
    fim_esperado = sorted({de_origem[(k, d)] for k in range(vagas) for d in b1.deps[n - 1]})
    if list(saida.deps[-1]) != fim_esperado:
        raise ValueError('dependências do FIM diferentes das do B1')
    return conferidas


def emular_programa_estatico(prog, grupo_k):
    """Emula montar_programa_tarefas e marcar_pre_carga_hc_baixo (programa_estatico_host.h) sobre o programa.

    @param prog: Programa
    @param grupo_k: GRUPO_K_MAXIMO
    @return: dict com níveis, máximo de pais, leques largos, contadores e entradas da pré-carga
    @throws ValueError: pai com id maior ou igual, produtora em dois conjuntos largos, contadores acima do limite ou
        down do HC com acessos fora do contrato (as mesmas recusas do HOST)
    """
    nt = len(prog.tarefas)
    nivel = [0] * nt
    maximo_pais, largos = 0, {}
    for i in range(nt):
        if prog.tarefas[i][1] == OPCODE_FIM:
            continue
        for p in prog.deps[i]:
            if p >= i:
                raise ValueError('pai com id maior ou igual ao da filha: %d -> %d' % (p, i))
            nivel[i] = max(nivel[i], nivel[p] + 1)
        distintos = sorted(set(prog.deps[i]))
        maximo_pais = max(maximo_pais, len(distintos))
        if len(distintos) > PAIS_MAXIMOS:
            largos.setdefault(tuple(distintos), []).append(i)
    contadores, contador_de = 0, {}
    for conjunto in largos:
        for i0 in range(0, len(conjunto), grupo_k):
            c = contadores
            contadores += 1
            if contadores > CONTADORES_MAXIMOS:
                raise ValueError('leque largo: contadores acima do limite')
            for produtora in conjunto[i0:i0 + grupo_k]:
                if produtora in contador_de:
                    raise ValueError('leque largo: produtora %d em dois conjuntos de pais largos' % produtora)
                contador_de[produtora] = c
    pre = 0
    for i, t in enumerate(prog.tarefas):
        if t[1] != OPCODE_GEMM or prog.parametro(i, PARAM_CORPO) != 2 or prog.parametro(i, PARAM_K) != HC_LARGURA or \
                prog.parametro(i, PARAM_M) != 4 or prog.parametro(i, 5):
            continue
        if prog.parametro(i, PARAM_N) not in (HC_LINHAS_BAIXO, HC_POSTO):
            continue
        if len(prog.acessos[i]) not in (7, 14, 21, 28):
            raise ValueError('PRE-HC-BAIXO: down HC com acessos fora do contrato na tarefa %d' % i)
        pre += 1
    return {'tarefas': nt, 'niveis': max(nivel) + 1, 'maximo_pais_distintos': maximo_pais,
            'conjuntos_largos': len(largos), 'contadores_grupo': contadores, 'pre_carga_hc_baixo': pre}


def principal(argv=None):
    """CLI: monta, reconfere, emula e grava MKG1, TSV e laudo.

    @param argv: argumentos (None = sys.argv)
    @return: int 0
    @throws ValueError: das conferências; FileExistsError saída já existente
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--raiz-gerador', type=Path, required=True)
    p.add_argument('--b1', type=Path, required=True)
    p.add_argument('--j4', type=Path, default=None)
    p.add_argument('--vagas', type=int, choices=(2, 3, 4), default=VAGAS)
    p.add_argument('--do-b1', action='store_true')
    p.add_argument('--tsv-ref', type=Path, default=None)
    p.add_argument('--saida', type=Path, required=True)
    p.add_argument('--modo', choices=('vagas', 'podada', 'intercalado'), required=True)
    p.add_argument('--familias', default='gdn,qsa,hc')
    p.add_argument('--laudo', type=Path, required=True)
    a = p.parse_args(argv)
    familias = set(x for x in a.familias.split(',') if x)
    if not familias <= {'gdn', 'qsa', 'hc', 'lm_head', 'podada_vagas', 'roteador', 'fc_draft', 'moe_vagas'}:
        raise ValueError('famílias fora do conjunto permitido: %s' % a.familias)
    if 'moe_vagas' in familias and 'roteador' not in familias:
        raise ValueError('moe_vagas exige roteador na mesma lista de famílias')
    mkg1_lote, justapor = importar()
    b1 = mkg1_lote.ler_programa(a.raiz_gerador, a.b1)
    linhas, mapas = justapor.mapear_buffers([b1.manifesto] * a.vagas)
    n = len(b1.tarefas)
    estatico_j4 = None
    tarefas_j4 = None
    if a.do_b1:
        manifesto_j4 = linhas
        tarefas, deps, acessos, parametros, resumo = montar_do_b1(b1, mapas, manifesto_j4, a.vagas, a.modo, familias)
        tsv_esperado = a.tsv_ref.read_bytes() if a.tsv_ref else None
    else:
        if a.j4 is None:
            raise ValueError('exige --j4 ou --do-b1')
        j4 = mkg1_lote.ler_programa(a.raiz_gerador, a.j4)
        n = conferir_j4(b1, j4, mapas, linhas)
        estatico_j4 = emular_programa_estatico(j4, GRUPO_K_MAXIMO)
        tarefas_j4, manifesto_j4 = len(j4.tarefas), j4.manifesto
        tarefas, deps, acessos, parametros, resumo = montar(b1, j4, mapas, n, a.modo, familias)
        del j4
        gc.collect()
        tsv_esperado = Path(str(a.j4) + '.tsv').read_bytes()
    prog = mkg1_lote.Programa(tarefas, deps, acessos, parametros, manifesto_j4)
    total_tarefas = len(tarefas)
    dados, manifesto = mkg1_lote.serializar(a.raiz_gerador, prog)
    del prog, tarefas, deps, acessos, parametros
    gc.collect()
    tsv_bytes = manifesto.encode()
    if tsv_esperado is not None and tsv_bytes != tsv_esperado:
        raise ValueError('TSV reescrito diferente do TSV de referência')
    mkg1, tsv = Path(str(a.saida) + '.mkg1'), Path(str(a.saida) + '.tsv')
    mkg1.parent.mkdir(parents=True, exist_ok=True)
    with open(mkg1, 'xb') as f:
        f.write(dados)
    with open(tsv, 'xb') as f:
        f.write(tsv_bytes)
    del dados
    gc.collect()
    relido = mkg1_lote.ler_programa(a.raiz_gerador, a.saida)
    conferidas = reconferir(b1, relido, mapas, n, a.modo, familias, vagas=a.vagas)
    estatico_novo = emular_programa_estatico(relido, GRUPO_K_MAXIMO)
    dados_sha = hashlib.sha256(mkg1.read_bytes()).hexdigest()
    tsv_sha = hashlib.sha256(tsv_bytes).hexdigest()
    laudo = {
        'modo': a.modo, 'vagas': a.vagas, 'familias': sorted(familias) if a.modo == 'vagas' else [],
        'b1': {'prefixo': str(a.b1), 'mkg1_sha256': hashlib.sha256(Path(str(a.b1) + '.mkg1').read_bytes()).hexdigest(),
               'tsv_sha256': hashlib.sha256(Path(str(a.b1) + '.tsv').read_bytes()).hexdigest(), 'tarefas': n},
        'j4_producao': None if a.do_b1 else {
            'prefixo': str(a.j4),
            'mkg1_sha256': hashlib.sha256(Path(str(a.j4) + '.mkg1').read_bytes()).hexdigest(),
            'tsv_sha256': tsv_sha, 'tarefas': tarefas_j4},
        'saida': {'prefixo': str(a.saida), 'mkg1_sha256': dados_sha,
                  'tsv_sha256': tsv_sha, 'tarefas': total_tarefas},
        'j4_producao_igual_justaposicao_concatenada': not a.do_b1,
        'montagem': resumo, 'reconferencia': conferidas,
        'programa_estatico_producao': estatico_j4, 'programa_estatico_novo': estatico_novo,
        'grupo_k_maximo': GRUPO_K_MAXIMO, 'aprovado': True,
    }
    a.laudo.parent.mkdir(parents=True, exist_ok=True)
    a.laudo.write_text(json.dumps(laudo, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: laudo[k] for k in ('modo', 'saida', 'montagem', 'reconferencia', 'programa_estatico_novo',
                                            'aprovado')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(principal())
