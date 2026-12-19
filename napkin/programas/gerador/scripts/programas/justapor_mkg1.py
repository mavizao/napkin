"""Lote justaposto direto sobre programas MKG1 já emitidos e os seus manifestos TSV (frente LOTE, 25/11/2026).

Responsabilidades:
- ler os MKG1 B1 pelo leitor auditado do gerador (grafo.abi.ler_binario) e os manifestos do host; um programa por
  sequência (lote heterogêneo, por exemplo draft-passo-m1x3-r1 na sequência 0 e -r3 na 1) ou um só replicado N vezes;
- escrever o MKG1 com as tarefas de cada sequência na ordem pedida (a última tarefa de cada B1, FIM sem acessos, vira
  um único FIM final com a união remapeada das dependências); os buffers do programa da sequência 0 nos mesmos ids;
  para cada sequência k >= 1, os buffers comuns (pesos e ENTRADAS_COMUNS_LOTE) ligados por nome ao comum já presente
  (ou acrescentados uma vez com o próprio nome) e os privados copiados com o nome `lote<k>.<nome>`;
- ordem das tarefas (--ordem): `concatenada` (padrão, a de sempre: a sequência 0 inteira, depois a 1, e assim por
  diante) ou `intercalada` (por índice B1: a tarefa i da sequência 0, a tarefa i da 1, ..., depois a i + 1; com B1 de
  tamanhos diferentes, a sequência que acabou sai da volta). Os buffers e o manifesto não dependem da ordem;
- recalcular o CSR de filhos como grafo.abi.tabelas (filhos na ordem das tarefas) e validar o resultado relendo-o com
  ler_binario;
- gravar o manifesto TSV do lote e imprimir o SHA-256 dos dois arquivos.

Uso: python3 -I justapor_mkg1.py --raiz-gerador <árvore do gerador> --b1 <prefixo B1> [<prefixo B1 da seq 1> ...]
     --saida <prefixo do lote> [--sequencias N] [--ordem concatenada|intercalada]
     (prefixo = caminho sem .mkg1/.tsv; com um só --b1, N é obrigatório)

Serve para justapor os programas que a produção realmente carrega (verify HCUP128, draft-passo-m1, publicar-m4, draft3
podada, formas do re-draft) sem depender do emissor que os gerou: cada tarefa de cada sequência é a tarefa B1 com os
mesmos bytes, só com buffers e dependências remapeados. A prova de que este caminho e o do gerador
(programa_estatico_alvo.justapor_lote) dão o mesmo programa no lote homogêneo é a igualdade de SHA-256 no verify-m4, no
draft-passo-m1 e no publicar-m4 do JUNCAO-POS-T6.

@package napkin.programas.gerador.scripts.programas
@llmdoc Sem GPU e sem estimativa. O MKG1 não carrega as marcas de grupo cooperativo: o host as deriva de opcode,
    CORPO, faixa e arestas, e com buffers disjuntos cada sequência tem os próprios grupos. O lote heterogêneo existe
    porque o re-draft fundido escolhe o programa pelo k aceito de cada sequência, que difere entre elas no mesmo passo.
    A ordem intercalada (LOTE-PESOS-P1-J4-INTERCALADO-20261202, proposta 1 da LOTE-PESOS-BITS-IGUAIS) põe as N cópias
    de cada tarefa B1 em ids vizinhos; como o programa estático ordena por (nível, id) e dá a k-ésima tarefa à CTA
    k mod grid (programa_estatico_host.h:81-85), as cópias da mesma fatia de peso caem em CTAs vizinhas. O remapeamento
    é crescente dentro de cada sequência, então todo pai continua com id menor. Com a ordem padrão a saída é byte a
    byte a da ferramenta de origem (FRENTE-LOTE-20261125/ferramentas/justapor_mkg1.py).
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

NOMES_SECOES = ("tarefas", "dependencias", "acessos", "parametros", "filhos_offsets", "filhos_ids")
OPCODE_FIM_CAMPO = 1  # posição do opcode no registro da tarefa
ORDENS = ("concatenada", "intercalada")
# Entradas comuns às sequências (mesma lista de programa_estatico_alvo.ENTRADAS_COMUNS_LOTE): o nível quente do
# Engram (16 GB, não cabe uma cópia por sequência) e a escala dele, readonly no passo. A cabeça podada do draft é
# privada: a cauda dela é refeita com os IDs do prompt de cada requisição (draft_selecao_texto=sim).
ENTRADAS_COMUNS_LOTE = frozenset({'global.engram.nivel_quente', 'global.engram.escala'})


def comum(categoria, nome):
    """Diz se o buffer é comum às sequências do lote.

    @param categoria: categoria no manifesto
    @param nome: nome no manifesto
    @return: bool peso ou entrada de ENTRADAS_COMUNS_LOTE
    """
    return categoria == 'peso' or (categoria == 'entrada' and nome in ENTRADAS_COMUNS_LOTE)


def ler_manifesto(caminho):
    """Linhas do manifesto TSV do host.

    @param caminho: Path do TSV
    @return: list de listas [id, nome, dtype, categoria, elementos] como texto
    @throws ValueError: id fora de ordem ou linha malformada
    """
    linhas = []
    for i, linha in enumerate(Path(caminho).read_text().splitlines()):
        partes = linha.split('\t')
        if len(partes) != 5 or int(partes[0]) != i:
            raise ValueError('manifesto malformado na linha %d: %r' % (i, linha))
        linhas.append(partes)
    return linhas


def mapear_buffers(manifestos):
    """Manifesto do lote e o mapa de buffers de cada sequência.

    @param manifestos: lista (uma por sequência) de manifestos B1 (ler_manifesto)
    @return: (linhas do manifesto do lote, lista de mapas id B1 -> id no lote)
    @throws ValueError: nome B1 já com prefixo de lote ou comum com contrato divergente entre programas
    @llmdoc A sequência 0 conserva ids e nomes; comuns das outras ligam por nome ao comum já presente.
    """
    linhas = [list(x) for x in manifestos[0]]
    comuns = {x[1]: int(x[0]) for x in manifestos[0] if comum(x[3], x[1])}
    mapas = [list(range(len(manifestos[0])))]
    for k, man in enumerate(manifestos[1:], start=1):
        mapa = []
        for _, nome, dtype, cat, elem in man:
            if nome.startswith('lote') and nome.split('.', 1)[0][4:].isdigit():
                raise ValueError('buffer B1 já com prefixo de lote: ' + nome)
            if comum(cat, nome):
                j = comuns.get(nome)
                if j is None:
                    j = comuns[nome] = len(linhas)
                    linhas.append([str(j), nome, dtype, cat, elem])
                elif linhas[j][2:] != [dtype, cat, elem]:
                    raise ValueError('buffer comum com contrato divergente entre programas: ' + nome)
                mapa.append(j)
                continue
            mapa.append(len(linhas))
            linhas.append([str(len(linhas)), 'lote%d.%s' % (k, nome), dtype, cat, elem])
        mapas.append(mapa)
    return linhas, mapas


def posicoes_por_ordem(tamanhos, ordem):
    """Posição no lote de cada tarefa não-FIM de cada sequência.

    @param tamanhos: lista com o número de tarefas não-FIM do B1 de cada sequência
    @param ordem: 'concatenada' ou 'intercalada'
    @return: list (uma por sequência) de list com a posição da tarefa i da sequência k
    @throws ValueError: ordem desconhecida
    @llmdoc Concatenada: base da sequência + i. Intercalada: os pares (i, k) em ordem crescente de i e, no empate, de
        k; com tamanhos iguais dá i·N + k. As duas são crescentes em i dentro de cada sequência.
    """
    if ordem not in ORDENS:
        raise ValueError('ordem desconhecida: %r' % (ordem,))
    if ordem == 'concatenada':
        posicoes, base = [], 0
        for n in tamanhos:
            posicoes.append([base + i for i in range(n)])
            base += n
        return posicoes
    posicoes = [[0] * n for n in tamanhos]
    pares = sorted((i, k) for k, n in enumerate(tamanhos) for i in range(n))
    for p, (i, k) in enumerate(pares):
        posicoes[k][i] = p
    return posicoes


def justapor(raiz, prefixos, ordem='concatenada', posicoes=None):
    """Monta as seções e o manifesto do lote justaposto.

    @param raiz: árvore do gerador (grafo.abi)
    @param prefixos: lista de prefixos B1, um por sequência (>= 2)
    @param ordem: 'concatenada' (padrão) ou 'intercalada' (posicoes_por_ordem)
    @param posicoes: mapa explícito (sequência, tarefa B1) -> posição, no formato de posicoes_por_ordem; None = o da
        ordem. Só as provas o passam (para montar um lote com ordem errada e ver o qualificador recusar)
    @return: (bytes do MKG1, texto do manifesto)
    @throws ValueError: menos de 2 sequências, última tarefa que não é FIM sem acessos, FIM no meio, nome já com
        prefixo de lote, comum divergente, ordem desconhecida ou programa recusado por ler_binario na releitura (um
        mapa de posições que não é permutação de 0..n−1 dá id fora da posição e cai aí)
    @llmdoc As tarefas saem na ordem das posições, com dependências, acessos e parâmetros contíguos nessa ordem
        (grafo_host.h:257 exige os offsets contíguos); o FIM fica por último, com a união remapeada e ordenada. Uma
        dependência do B1 vale só entre tarefas não-FIM (o FIM é a última tarefa de cada B1).
    """
    sys.path.insert(0, str(raiz))
    from grafo.abi import PALAVRAS_ACESSO, PALAVRAS_TAREFA, VERSAO, ler_binario
    from grafo.descritores import Opcode
    if len(prefixos) < 2:
        raise ValueError('lote justaposto exige 2 ou mais sequências')
    programas, manifestos = [], []
    for prefixo in prefixos:
        nbuf, s = ler_binario(Path(str(prefixo) + '.mkg1').read_bytes())
        man = ler_manifesto(str(prefixo) + '.tsv')
        if nbuf != len(man):
            raise ValueError('%s: MKG1 com %d buffers e manifesto com %d' % (prefixo, nbuf, len(man)))
        tar = [s['tarefas'][i:i + PALAVRAS_TAREFA] for i in range(0, len(s['tarefas']), PALAVRAS_TAREFA)]
        if tar[-1][OPCODE_FIM_CAMPO] != int(Opcode.FIM) or tar[-1][10] != 0:
            raise ValueError('%s: última tarefa não é FIM sem acessos' % prefixo)
        if any(t[OPCODE_FIM_CAMPO] == int(Opcode.FIM) for t in tar[:-1]):
            raise ValueError('%s: FIM fora da última tarefa' % prefixo)
        acc = [s['acessos'][i:i + PALAVRAS_ACESSO] for i in range(0, len(s['acessos']), PALAVRAS_ACESSO)]
        programas.append((tar, s['dependencias'], acc, s['parametros']))
        manifestos.append(man)
    linhas, mapas = mapear_buffers(manifestos)
    if posicoes is None:
        posicoes = posicoes_por_ordem([len(tar) - 1 for tar, _, _, _ in programas], ordem)
    saida = sorted((posicoes[k][i], k, i) for k, (tar, _, _, _) in enumerate(programas) for i in range(len(tar) - 1))
    novas_t, novas_d, novos_a, novos_p = [], [], [], []
    deps_por_tarefa, d_fim = [], set()
    for posicao, k, i in saida:
        tar, dep, acc, par = programas[k]
        t0 = tar[i]
        t = list(t0)
        d = [posicoes[k][x] for x in dep[t[7]:t[7] + t[8]]]
        p = par[3 * t[11]:3 * (t[11] + t[12])]
        t[0], t[7], t[9], t[11] = posicao, len(novas_d), len(novos_a) // PALAVRAS_ACESSO, len(novos_p) // 3
        novas_t.extend(t)
        novas_d.extend(d)
        deps_por_tarefa.append(d)
        for r in acc[t0[9]:t0[9] + t0[10]]:
            novos_a.extend([mapas[k][r[0]]] + list(r[1:]))
        novos_p.extend(p)
    for k, (tar, dep, _, _) in enumerate(programas):
        fim = tar[-1]
        d_fim.update(posicoes[k][x] for x in dep[fim[7]:fim[7] + fim[8]])
    base = len(saida)
    fim, par0 = programas[0][0][-1], programas[0][3]
    d_fim = sorted(d_fim)
    t = list(fim)
    t[0], t[7], t[8], t[9], t[11] = base, len(novas_d), len(d_fim), len(novos_a) // PALAVRAS_ACESSO, len(novos_p) // 3
    novos_p.extend(par0[3 * fim[11]:3 * (fim[11] + fim[12])])
    novas_t.extend(t)
    novas_d.extend(d_fim)
    deps_por_tarefa.append(d_fim)
    filhos = [[] for _ in deps_por_tarefa]
    for i, d in enumerate(deps_por_tarefa):
        for x in d:
            filhos[x].append(i)
    offsets, ids = [0], []
    for f in filhos:
        ids.extend(f)
        offsets.append(len(ids))
    secoes = {'tarefas': novas_t, 'dependencias': novas_d, 'acessos': novos_a, 'parametros': novos_p,
              'filhos_offsets': offsets, 'filhos_ids': ids}
    cabecalho = struct.pack('<4sIII', b'MKG1', VERSAO, len(secoes), len(linhas))
    offset = len(cabecalho) + len(secoes) * struct.calcsize('<24sQQ')
    diretorio, blocos = bytearray(), []
    for nome in NOMES_SECOES:
        palavras = secoes[nome]
        bloco = struct.pack('<%dI' % len(palavras), *palavras)
        diretorio += struct.pack('<24sQQ', nome.encode('ascii'), len(palavras), offset)
        blocos.append(bloco)
        offset += len(bloco)
    dados = b''.join([cabecalho, bytes(diretorio), *blocos])
    ler_binario(dados)
    manifesto = ''.join('\t'.join(x) + '\n' for x in linhas)
    return dados, manifesto


def prefixos_do_lote(b1, sequencias):
    """Lista de prefixos B1, um por sequência.

    @param b1: prefixos dados no --b1
    @param sequencias: N do --sequencias ou None
    @return: list de Path
    @throws ValueError: um só --b1 sem N, ou N divergente do número de --b1
    """
    if len(b1) == 1:
        if sequencias is None:
            raise ValueError('com um só --b1, --sequencias é obrigatório')
        return list(b1) * sequencias
    if sequencias is not None and sequencias != len(b1):
        raise ValueError('--sequencias diverge do número de --b1')
    return list(b1)


def main(argv=None):
    """CLI: justapõe e grava o MKG1 e o manifesto do lote.

    @param argv: argumentos (None = sys.argv)
    @return: int 0
    @throws ValueError: das validações de justapor; FileExistsError saída já existente
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--raiz-gerador', type=Path, required=True)
    p.add_argument('--b1', type=Path, nargs='+', required=True)
    p.add_argument('--saida', type=Path, required=True)
    p.add_argument('--sequencias', type=int)
    p.add_argument('--ordem', choices=ORDENS, default='concatenada')
    a = p.parse_args(argv)
    prefixos = prefixos_do_lote(a.b1, a.sequencias)
    dados, manifesto = justapor(a.raiz_gerador, prefixos, a.ordem)
    mkg1, tsv = Path(str(a.saida) + '.mkg1'), Path(str(a.saida) + '.tsv')
    mkg1.parent.mkdir(parents=True, exist_ok=True)
    with open(mkg1, 'xb') as f:
        f.write(dados)
    with open(tsv, 'x', encoding='ascii', newline='\n') as f:
        f.write(manifesto)
    print(json.dumps({'mkg1': str(mkg1), 'mkg1_sha256': hashlib.sha256(dados).hexdigest(), 'tsv': str(tsv),
                      'tsv_sha256': hashlib.sha256(manifesto.encode()).hexdigest(), 'sequencias': len(prefixos),
                      'ordem': a.ordem, 'origem': [str(x) for x in prefixos]}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
