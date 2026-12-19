"""Monta o draft-passo-m1x3 com a cabeça podada (cópia compacta de N linhas) a partir do programa de produção.

Responsabilidades:
- ler o MKG1 e o TSV de produção (DRAFTS-UNIDOS-r1, ou os draft-passo-m1x3-r<k> da A4, que contêm as mesmas tarefas
  dos drafts) pela ABI do HOST (grafo.abi.ler_binario);
- acrescentar ao manifesto os bancos compactos (peso INT8, escala F32 e mapa I32, entradas próprias) e, por draft,
  logits BF16 [N] e parciais F32/I64 [PARTES];
- trocar, em cada draft d1..d3, as 320 tarefas CORPO 61 da cabeça completa por PARTES tarefas CORPO 61 nas faixas
  R x 448 + (PARTES − R) x 384 da cópia compacta (7 acessos: x, peso, escala, logits, valor, índice, mapa), com as
  mesmas dependências; o ARGMAX final passa a N, PARTES e lê os parciais novos; a FIM depende de todas as tarefas;
  N = 32768 (padrão, PARTES 80, a r70), 36992 (91), 49152 (120) ou 65536 (160), as formas da r2;
- serializar, reler com ler_binario e conferir o contrato novo (espelho de head_faixa_w8a16/argmax HOST) e que
  toda outra tarefa é palavra a palavra a original (salvo id, offsets e dependências renumeradas).

Uso: python3 -I montar_programa_podado.py [--n N] <origem.mkg1> <origem.tsv> <destino.mkg1> <destino.tsv>

O grafo/ e as dimensões do modelo vêm da pasta `gerador` (dois níveis acima desta pasta).

@package napkin.programas.gerador.scripts.programas
@llmdoc Os buffers antigos (lm_head completa, logits e parciais de 320) ficam no manifesto sem acesso: os ids
    0..172 não mudam, então os estados aliasados ao draft M1 e as entradas do lote continuam nos mesmos ids.
    Recusa (ValueError) qualquer forma inesperada; nada é inferido em silêncio. K (hidden) e o N da cabeça completa
    (vocabulário) saem do cabeçalho de dimensões; as 320 partes do ARGMAX completo são da partição da cabeça, não do
    modelo.
"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from grafo.abi import PALAVRAS_ACESSO, PALAVRAS_TAREFA, VERSAO, Parametro, _palavras_u32, ler_binario  # noqa: E402
from grafo.descritores import Opcode  # noqa: E402
from modelo.dimensoes_modelo import dimensao  # noqa: E402

LARGA, ESTREITA = 448, 384
# Formas admitidas pelo device (u6_podada_partes, saida_composta.h da draft-cabeca-podada-r2): N -> PARTES.
FORMAS = {32768: 80, 36992: 91, 49152: 120, 65536: 160}
N_PODADA = PARTES_PODADA = R_PODADA = CORTE = 0


def configurar(n):
    """Fixa N, PARTES, faixas largas e corte da cabeça podada (R x 448 + (PARTES − R) x 384 = N).

    @param n: colunas da cópia compacta (chave de FORMAS)
    @return: None
    @throws ValueError: N fora da tabela ou leiaute inválido
    """
    global N_PODADA, PARTES_PODADA, R_PODADA, CORTE
    if n not in FORMAS:
        raise ValueError('N %d fora das formas da cabeça podada %s' % (n, sorted(FORMAS)))
    N_PODADA, PARTES_PODADA = n, FORMAS[n]
    R_PODADA = n // 64 - 6 * PARTES_PODADA
    CORTE = R_PODADA * LARGA
    if not 0 < R_PODADA < PARTES_PODADA or CORTE + (PARTES_PODADA - R_PODADA) * ESTREITA != n:
        raise ValueError('leiaute 448/384 inválido para N %d' % n)


configurar(32768)
K = dimensao('OCULTO')
VOCABULARIO = dimensao('VOCABULARIO')
LER, GRAVAR = 1, 2
TAMANHO = {'f32': 4, 'bf16': 2, 'fp8': 1, 'i32': 4, 'i64': 8}
NOMES_SECOES = ('tarefas', 'dependencias', 'acessos', 'parametros', 'filhos_offsets', 'filhos_ids')


def faixas_podadas():
    """Faixas (início, quantidade) da cópia compacta, na ordem do índice da faixa.

    @return: lista de PARTES_PODADA pares
    """
    r = [(i * LARGA, LARGA) for i in range(R_PODADA)]
    r += [(CORTE + j * ESTREITA, ESTREITA) for j in range(PARTES_PODADA - R_PODADA)]
    if r[-1][0] + r[-1][1] != N_PODADA:
        raise ValueError('faixas podadas não cobrem %d colunas' % N_PODADA)
    return r


def faixa_podada(inicio, quantidade):
    """Espelho de podada_faixa (saida_composta_host.h).

    @param inicio: coluna compacta
    @param quantidade: colunas
    @return: índice da faixa ou None
    """
    if inicio < CORTE:
        return inicio // LARGA if quantidade == LARGA and inicio % LARGA == 0 else None
    d = inicio - CORTE
    if quantidade != ESTREITA or d % ESTREITA:
        return None
    t = R_PODADA + d // ESTREITA
    return t if t < PARTES_PODADA else None


def ler_manifesto(caminho):
    """Linhas (id, nome, dtype, categoria, elementos) do TSV.

    @param caminho: manifesto
    @return: lista de tuplas
    @throws ValueError: ids fora de ordem
    """
    r = []
    with open(caminho, encoding='utf-8') as f:
        for linha in f:
            if not linha.strip():
                continue
            c = linha.rstrip('\n').split('\t')
            if int(c[0]) != len(r):
                raise ValueError('manifesto com ids fora de ordem')
            r.append((int(c[0]), c[1], c[2], c[3], int(c[4])))
    return r


def decodificar(secoes):
    """Registros das tarefas (palavras, dependências, acessos crus, parâmetros crus e por nome).

    @param secoes: seções de ler_binario
    @return: lista de dicionários
    """
    t_, de, ac, pa = secoes['tarefas'], secoes['dependencias'], secoes['acessos'], secoes['parametros']
    r = []
    for i in range(len(t_) // PALAVRAS_TAREFA):
        w = t_[i * PALAVRAS_TAREFA:(i + 1) * PALAVRAS_TAREFA]
        cru = pa[3 * w[11]:3 * (w[11] + w[12])]
        params = {Parametro(cru[3 * j]).name: cru[3 * j + 1] | (cru[3 * j + 2] << 32) for j in range(w[12])}
        r.append(dict(palavras=list(w), deps=list(de[w[7]:w[7] + w[8]]),
                      acessos=[list(ac[PALAVRAS_ACESSO * j:PALAVRAS_ACESSO * (j + 1)]) for j in range(w[9], w[9] + w[10])],
                      params_cru=list(cru), params=params))
    return r


def acesso(buffer, modo, inicio, quantidade):
    """Acesso cru de 8 palavras (volume = quantidade).

    @return: lista de palavras
    """
    return [buffer, modo, inicio & 0xffffffff, inicio >> 32, quantidade & 0xffffffff, quantidade >> 32,
            quantidade & 0xffffffff, quantidade >> 32]


def trocar_parametro(cru, nome, valor):
    """Troca o valor de um parâmetro existente nas palavras cruas.

    @param cru: palavras (id, lo, hi) * n
    @param nome: nome do Parametro
    @param valor: valor novo
    @return: palavras novas
    @throws ValueError: parâmetro ausente
    """
    r = list(cru)
    for j in range(0, len(r), 3):
        if r[j] == int(Parametro[nome]):
            r[j + 1], r[j + 2] = valor & 0xffffffff, valor >> 32
            return r
    raise ValueError('parâmetro %s ausente' % nome)


def bytes_acessos(acessos, dtypes):
    """Bytes lidos e gravados como grafo.abi.tabelas (volume x tamanho do dtype por modo).

    @return: (leitura, escrita)
    """
    le = gr = 0
    for a in acessos:
        b = (a[6] | (a[7] << 32)) * TAMANHO[dtypes[a[0]]]
        if a[1] & LER:
            le += b
        if a[1] & GRAVAR:
            gr += b
    return le, gr


def com_custos(palavras, flops, leitura, escrita):
    """Grava flops/bytes nas palavras 14..19 do descritor.

    @return: palavras novas
    """
    w = list(palavras)
    w[14], w[15], w[16], w[17], w[18], w[19] = (flops & 0xffffffff, flops >> 32, leitura & 0xffffffff,
                                                leitura >> 32, escrita & 0xffffffff, escrita >> 32)
    return w


def serializar(tarefas, nbuffers):
    """Seções e arquivo MKG1 no leiaute de grafo.abi.serializar.

    @param tarefas: registros com id final em palavras[0] e deps finais
    @param nbuffers: buffers do manifesto
    @return: bytes
    """
    sec = {n: [] for n in NOMES_SECOES}
    filhos = [[] for _ in tarefas]
    for t in tarefas:
        w = list(t['palavras'])
        w[7], w[8] = len(sec['dependencias']), len(t['deps'])
        w[9], w[10] = len(sec['acessos']) // PALAVRAS_ACESSO, len(t['acessos'])
        w[11], w[12] = len(sec['parametros']) // 3, len(t['params_cru']) // 3
        sec['tarefas'].extend(w)
        sec['dependencias'].extend(t['deps'])
        for a in t['acessos']:
            sec['acessos'].extend(a)
        sec['parametros'].extend(t['params_cru'])
        for d in t['deps']:
            filhos[d].append(w[0])
    sec['filhos_offsets'] = [0]
    for f in filhos:
        sec['filhos_ids'].extend(sorted(f))
        sec['filhos_offsets'].append(len(sec['filhos_ids']))
    cab = struct.pack('<4sIII', b'MKG1', VERSAO, len(NOMES_SECOES), nbuffers)
    offset = len(cab) + len(NOMES_SECOES) * struct.calcsize('<24sQQ')
    diretorio, blocos = bytearray(), []
    for n in NOMES_SECOES:
        b = _palavras_u32(sec[n])
        diretorio += struct.pack('<24sQQ', n.encode('ascii'), len(sec[n]), offset)
        blocos.append(b)
        offset += len(b)
    return b''.join([cab, bytes(diretorio), *blocos])


def montar(tarefas, manifesto):
    """Troca as cabeças e devolve (tarefas novas, manifesto novo, mapa id antigo -> novo).

    @param tarefas: registros decodificados da origem
    @param manifesto: linhas do TSV da origem
    @return: tupla
    @throws ValueError: forma da origem fora do esperado
    """
    nomes = [m[1] for m in manifesto]
    dtypes = [m[2] for m in manifesto]
    novos = list(manifesto)

    def novo_buffer(nome, dtype, categoria, elementos):
        if nome in nomes:
            raise ValueError('buffer %s já existe' % nome)
        novos.append((len(novos), nome, dtype, categoria, elementos))
        nomes.append(nome)
        dtypes.append(dtype)
        return len(novos) - 1

    b_peso = novo_buffer('global.draft.cabeca_podada.peso', 'fp8', 'entrada', N_PODADA * K)
    b_escala = novo_buffer('global.draft.cabeca_podada.escala', 'f32', 'entrada', N_PODADA)
    b_mapa = novo_buffer('global.draft.cabeca_podada.mapa', 'i32', 'entrada', N_PODADA)
    argmaxes = [t for t in tarefas if t['palavras'][1] == int(Opcode.ARGMAX)]
    if len(argmaxes) != 3:
        raise ValueError('esperados 3 ARGMAX')
    por_id = {t['palavras'][0]: t for t in tarefas}
    troca = {}
    for k, am in enumerate(argmaxes, 1):
        p = 'global.draft.d%d' % k
        if am['params'] != dict(CORPO=63, M=1, N=VOCABULARIO, PARTES=320) or \
                [nomes[a[0]] for a in am['acessos']] != [p + '.mtp.argmax.valores', p + '.mtp.argmax.indices', p,
                                                          p + '.mtp.argmax.nao_finito']:
            raise ValueError('ARGMAX %s fora da forma de produção' % p)
        cabecas = [por_id[d] for d in am['deps']]
        if len(cabecas) != 320 or any(c['params'] != dict(CORPO=61, K=K, M=1, N=VOCABULARIO) or
                                      c['palavras'][1] != int(Opcode.GEMM) for c in cabecas):
            raise ValueError('ARGMAX %s sem as 320 cabeças M1 CORPO 61' % p)
        ids = [c['palavras'][0] for c in cabecas]
        if ids != list(range(ids[0], ids[0] + 320)) or any(c['deps'] != cabecas[0]['deps'] for c in cabecas):
            raise ValueError('cabeças de %s não contíguas ou com dependências diferentes' % p)
        x = cabecas[0]['acessos'][0]
        if nomes[x[0]] != p + '.mtp.hyper_connection_mixer.mix.saida' or x[1] != LER:
            raise ValueError('entrada da cabeça de %s inesperada' % p)
        b_logits = novo_buffer(p + '.mtp.logits_podada', 'bf16', 'temporario', N_PODADA)
        b_val = novo_buffer(p + '.mtp.argmax_podada.valores', 'f32', 'temporario', PARTES_PODADA)
        b_ind = novo_buffer(p + '.mtp.argmax_podada.indices', 'i64', 'temporario', PARTES_PODADA)
        flops_linha = (cabecas[0]['palavras'][14] | (cabecas[0]['palavras'][15] << 32)) // cabecas[0]['palavras'][6]
        modelo = cabecas[0]
        novas = []
        for f, (ini, q) in enumerate(faixas_podadas()):
            acs = [list(x), acesso(b_peso, LER, ini * K, q * K), acesso(b_escala, LER, ini, q),
                   acesso(b_logits, GRAVAR, ini, q), acesso(b_val, GRAVAR, f, 1), acesso(b_ind, GRAVAR, f, 1),
                   acesso(b_mapa, LER, 0, N_PODADA)]
            w = list(modelo['palavras'])
            w[5], w[6] = ini, q
            le, gr = bytes_acessos(acs, dtypes)
            novas.append(dict(palavras=com_custos(w, flops_linha * q, le, gr), deps=list(modelo['deps']),
                              acessos=acs, params_cru=trocar_parametro(modelo['params_cru'], 'N', N_PODADA),
                              params=dict(CORPO=61, K=K, M=1, N=N_PODADA), nova=True))
        acs = [acesso(b_val, LER, 0, PARTES_PODADA), acesso(b_ind, LER, 0, PARTES_PODADA),
               list(am['acessos'][2]), list(am['acessos'][3])]
        le, gr = bytes_acessos(acs, dtypes)
        cru = trocar_parametro(trocar_parametro(am['params_cru'], 'N', N_PODADA), 'PARTES', PARTES_PODADA)
        flops = am['palavras'][14] | (am['palavras'][15] << 32)
        troca[ids[0]] = (set(ids), novas, am['palavras'][0],
                         dict(palavras=com_custos(am['palavras'], flops, le, gr), acessos=acs, params_cru=cru))
    saida, velho_novo, removidas = [], {}, set()
    for ids, _, _, _ in troca.values():
        removidas |= ids
    cabeca_nova_de = {}
    for t in tarefas:
        tid = t['palavras'][0]
        if tid in troca:
            ids, novas, am_id, _ = troca[tid]
            cabeca_nova_de[am_id] = []
            for nv in novas:
                cabeca_nova_de[am_id].append(len(saida))
                saida.append(dict(nv, origem=None))
        if tid in removidas:
            continue
        velho_novo[tid] = len(saida)
        saida.append(dict(t, origem=tid))
    trocas_argmax = {v[2]: v[3] for v in troca.values()}
    for i, t in enumerate(saida):
        t['palavras'] = list(t['palavras'])
        t['palavras'][0] = i
        if t.get('nova'):
            t['deps'] = [velho_novo[d] for d in t['deps']]
            continue
        o = t['origem']
        if o in trocas_argmax:
            t.update(trocas_argmax[o])
            t['palavras'][0] = i
            t['deps'] = cabeca_nova_de[o]
        elif t['palavras'][1] == int(Opcode.FIM):
            if t['deps'] != list(range(o)):
                raise ValueError('FIM da origem não depende de todas as tarefas anteriores')
            t['deps'] = list(range(i))
        else:
            if any(d in removidas for d in t['deps']):
                raise ValueError('tarefa %d depende de cabeça removida' % o)
            t['deps'] = [velho_novo[d] for d in t['deps']]
    return saida, novos, velho_novo


def conferir(binario, manifesto, origem, velho_novo):
    """Relê o destino e confere o contrato da cabeça podada e a identidade das demais tarefas.

    @param binario: MKG1 novo
    @param manifesto: TSV novo
    @param origem: tarefas decodificadas da origem
    @param velho_novo: mapa de ids
    @return: dicionário do recibo
    @throws ValueError: qualquer divergência
    """
    nb, sec = ler_binario(binario)
    if nb != len(manifesto):
        raise ValueError('contagem de buffers')
    nomes = [m[1] for m in manifesto]
    dt = [m[2] for m in manifesto]
    el = [m[4] for m in manifesto]
    cat = [m[3] for m in manifesto]
    novas = decodificar(sec)
    novo_velho = {v: k for k, v in velho_novo.items()}
    cabecas = argmax = 0
    for t in novas:
        w, a = t['palavras'], t['acessos']
        ini = lambda x: x[2] | (x[3] << 32)  # noqa: E731
        qtd = lambda x: x[4] | (x[5] << 32)  # noqa: E731
        if w[0] not in novo_velho:
            f = faixa_podada(w[5], w[6])
            if t['params'] != dict(CORPO=61, K=K, M=1, N=N_PODADA) or w[1] != int(Opcode.GEMM) or f is None or \
                    len(a) != 7:
                raise ValueError('cabeça podada %d fora da forma' % w[0])
            L = w[6]
            ok = (dt[a[0][0]] == 'bf16' and ini(a[0]) % K == 0 and qtd(a[0]) == K and a[0][1] == LER and
                  dt[a[1][0]] == 'fp8' and cat[a[1][0]] == 'entrada' and el[a[1][0]] == N_PODADA * K and
                  ini(a[1]) == w[5] * K and qtd(a[1]) == L * K and a[1][1] == LER and
                  dt[a[2][0]] == 'f32' and cat[a[2][0]] == 'entrada' and el[a[2][0]] == N_PODADA and
                  ini(a[2]) == w[5] and qtd(a[2]) == L and
                  dt[a[3][0]] == 'bf16' and el[a[3][0]] == N_PODADA and ini(a[3]) == w[5] and qtd(a[3]) == L and
                  a[3][1] == GRAVAR and
                  dt[a[4][0]] == 'f32' and el[a[4][0]] == PARTES_PODADA and ini(a[4]) == f and qtd(a[4]) == 1 and
                  dt[a[5][0]] == 'i64' and el[a[5][0]] == PARTES_PODADA and ini(a[5]) == f and qtd(a[5]) == 1 and
                  dt[a[6][0]] == 'i32' and cat[a[6][0]] == 'entrada' and el[a[6][0]] == N_PODADA and
                  ini(a[6]) == 0 and qtd(a[6]) == N_PODADA and a[6][1] == LER and
                  len({x[0] for x in a}) == 7)
            if not ok:
                raise ValueError('acessos da cabeça podada %d fora do contrato' % w[0])
            cabecas += 1
            continue
        v = origem[novo_velho[w[0]]]
        if w[1] == int(Opcode.ARGMAX):
            P = PARTES_PODADA
            if t['params'] != dict(CORPO=63, M=1, N=N_PODADA, PARTES=P) or len(t['deps']) != P or \
                    nomes[a[0][0]].split('.mtp.')[1] != 'argmax_podada.valores' or qtd(a[0]) != P or ini(a[0]) or \
                    nomes[a[1][0]].split('.mtp.')[1] != 'argmax_podada.indices' or qtd(a[1]) != P or ini(a[1]) or \
                    a[2] != v['acessos'][2] or a[3] != v['acessos'][3]:
                raise ValueError('ARGMAX %d fora da forma podada' % w[0])
            for d in t['deps']:
                c = novas[d]
                if d in novo_velho or c['acessos'][4][0] != a[0][0] or c['acessos'][5][0] != a[1][0]:
                    raise ValueError('ARGMAX %d depende de tarefa que não é a sua cabeça podada' % w[0])
            argmax += 1
            continue
        mesmas = [i for i in range(PALAVRAS_TAREFA) if i not in (0, 7, 8, 9, 11)]
        if [w[i] for i in mesmas] != [v['palavras'][i] for i in mesmas] or a != v['acessos'] or \
                t['params_cru'] != v['params_cru']:
            raise ValueError('tarefa %d mudou além de id/offsets/dependências' % w[0])
        if w[1] == int(Opcode.FIM):
            if t['deps'] != list(range(w[0])):
                raise ValueError('FIM nova não depende de todas as tarefas')
        elif t['deps'] != [velho_novo[d] for d in v['deps']]:
            raise ValueError('dependências da tarefa %d não são as da origem' % w[0])
    if cabecas != 3 * PARTES_PODADA or argmax != 3:
        raise ValueError('esperadas %d cabeças podadas e 3 ARGMAX: %d/%d' % (3 * PARTES_PODADA, cabecas, argmax))
    return dict(tarefas_origem=len(origem), tarefas_destino=len(novas), cabecas_podadas=cabecas, argmax=argmax,
                **({} if N_PODADA == 32768 else dict(n=N_PODADA, partes=PARTES_PODADA)),
                buffers=nb)


def principal():
    """Monta, confere e grava destino e recibo.

    @return: None
    """
    if len(sys.argv) == 7 and sys.argv[1] == '--n':
        configurar(int(sys.argv[2]))
        del sys.argv[1:3]
    if len(sys.argv) != 5:
        raise SystemExit('uso: montar_programa_podado.py [--n N] <origem.mkg1> <origem.tsv> <destino.mkg1> <destino.tsv>')
    nb, sec = ler_binario(open(sys.argv[1], 'rb').read())
    manifesto = ler_manifesto(sys.argv[2])
    if nb != len(manifesto):
        raise ValueError('manifesto e MKG1 com contagens de buffer diferentes')
    origem = decodificar(sec)
    saida, novo_manifesto, velho_novo = montar(origem, manifesto)
    binario = serializar(saida, len(novo_manifesto))
    recibo = conferir(binario, novo_manifesto, origem, velho_novo)
    with open(sys.argv[3], 'wb') as f:
        f.write(binario)
    with open(sys.argv[4], 'w', encoding='utf-8', newline='\n') as f:
        for m in novo_manifesto:
            f.write('%d\t%s\t%s\t%s\t%d\n' % m)
    with open(sys.argv[3] + '.recibo.json', 'w', encoding='utf-8') as f:
        json.dump(recibo, f, indent=1)
    print(json.dumps(recibo))


if __name__ == '__main__':
    principal()
