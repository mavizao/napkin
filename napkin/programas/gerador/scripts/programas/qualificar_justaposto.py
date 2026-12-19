"""Qualificação a seco de um programa de lote justaposto contra os programas B1 de origem (frente LOTE, 25/11/2026).

Responsabilidades:
- ler os MKG1 pelo leitor auditado do gerador (grafo.abi.ler_binario) e os manifestos TSV do host;
- conferir que os buffers do B1 da sequência 0 continuam nos mesmos ids e com o mesmo contrato; que, para cada
  sequência k, cada buffer comum do B1 dela (justapor_mkg1.comum: pesos e o nível quente do Engram) existe no lote com o
  mesmo nome e contrato, e cada buffer privado existe como `lote<k>.<nome>` (k >= 1) com o mesmo contrato;
- conferir, tarefa por tarefa, que a tarefa i da sequência k está na posição que a ordem pedida dá a ela
  (posicao_esperada) e é a tarefa i do B1 dela com o mesmo registro (opcode, camada, requisição, cabeça, faixa,
  contagens, flops e bytes), os mesmos parâmetros, os mesmos acessos (modo, início, quantidade, volume) só com o buffer
  remapeado pelo nome e as dependências remapeadas pela mesma regra de posição; e que há um único FIM final cujas
  dependências são a união remapeada das dos B1;
- conferir que nenhuma tarefa grava um buffer comum e que nenhum buffer privado é tocado por duas sequências;
- imprimir um laudo JSON e sair com 0 só se tudo conferir.

Uso: python3 -I qualificar_justaposto.py --raiz-gerador <árvore do gerador> --b1 <prefixo B1> [<prefixo da seq 1> ...]
     --lote <prefixo lote> [--sequencias N] [--ordem concatenada|intercalada] [--json laudo.json]
     (prefixo = caminho sem a extensão .mkg1/.tsv)

Não usa GPU nem estima tempo: confere só a identidade estrutural que garante bits iguais por construção (cada tarefa
de cada sequência é a mesma tarefa B1 sobre buffers privados).

@package napkin.programas.gerador.scripts.programas
@llmdoc Prova a seco da propriedade "mesma aritmética por sequência" do lote justaposto, inclusive heterogêneo (um B1
    por sequência). A expectativa de cada buffer sai do nome e a de cada posição sai de uma fórmula própria
    (posicao_esperada), sem reaproveitar o mapa da ferramenta que justapõe. A ordem é parâmetro (LOTE-PESOS-P1-J4-
    INTERCALADO-20261202): a ordem padrão confere o que a ferramenta de origem (FRENTE-LOTE-20261125/ferramentas/
    qualificar_justaposto.py) conferia; a intercalada exige as N cópias de cada tarefa B1 em posições vizinhas. Não
    prova os bits medidos, que são da prova na GPU (md5 de cada sequência igual ao do lote 1).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from justapor_mkg1 import ORDENS, comum, prefixos_do_lote  # noqa: E402  (a mesma regra de buffer comum)

GRAVAR = 2  # bit de gravação de grafo.descritores.Modo


def posicao_esperada(tamanhos, ordem, k, i):
    """Posição no lote da tarefa não-FIM i da sequência k.

    @param tamanhos: tarefas não-FIM do B1 de cada sequência
    @param ordem: 'concatenada' ou 'intercalada'
    @param k: sequência
    @param i: índice da tarefa no B1 (0 <= i < tamanhos[k])
    @return: int posição
    @throws ValueError: ordem desconhecida
    @llmdoc Fórmula fechada, escrita à parte de justapor_mkg1.posicoes_por_ordem: concatenada = soma dos tamanhos das
        sequências anteriores + i; intercalada = tarefas de índice menor que i em todas as sequências
        (soma de min(tamanho, i)) + sequências anteriores a k que ainda têm a tarefa i.
    """
    if ordem == 'concatenada':
        return sum(tamanhos[:k]) + i
    if ordem == 'intercalada':
        return sum(min(n, i) for n in tamanhos) + sum(1 for n in tamanhos[:k] if n > i)
    raise ValueError('ordem desconhecida: %r' % (ordem,))


def ler_manifesto(caminho):
    """Linhas do manifesto TSV do host.

    @param caminho: Path do TSV (id, nome, dtype, categoria, elementos)
    @return: list de tuplas (nome, dtype, categoria, elementos) na ordem dos ids
    @throws ValueError: id fora de ordem ou linha malformada
    """
    linhas = []
    for i, linha in enumerate(Path(caminho).read_text().splitlines()):
        partes = linha.split('\t')
        if len(partes) != 5 or int(partes[0]) != i:
            raise ValueError('manifesto malformado na linha %d: %r' % (i, linha))
        linhas.append((partes[1], partes[2], partes[3], int(partes[4])))
    return linhas


def registros(secoes, palavras):
    """Fatia uma seção em registros de tamanho fixo.

    @param secoes: lista de palavras uint32
    @param palavras: palavras por registro
    @return: list de listas
    """
    return [secoes[i:i + palavras] for i in range(0, len(secoes), palavras)]


def qualificar(raiz, prefixos, lote, ordem='concatenada'):
    """Confere o programa justaposto contra os B1.

    @param raiz: árvore do gerador (para importar grafo.abi)
    @param prefixos: prefixos B1, um por sequência
    @param lote: prefixo do programa justaposto
    @param ordem: ordem esperada das tarefas no lote ('concatenada', padrão, ou 'intercalada')
    @return: dict laudo com 'aprovado', a ordem conferida e as contagens/divergências
    @throws ValueError: ordem desconhecida; os de ler_binario e ler_manifesto
    @llmdoc Tarefa fora da posição da ordem pedida aparece como "registro diverge" (o id não bate com a posição) ou
        como "acesso diverge" (a tarefa de outra sequência está naquela posição).
    """
    if ordem not in ORDENS:
        raise ValueError('ordem desconhecida: %r' % (ordem,))
    sys.path.insert(0, str(raiz))
    from grafo.abi import PALAVRAS_ACESSO, PALAVRAS_TAREFA, ler_binario
    n = len(prefixos)
    nbl, sl = ler_binario(Path(str(lote) + '.mkg1').read_bytes())
    ml = ler_manifesto(str(lote) + '.tsv')
    erros = []
    if nbl != len(ml):
        erros.append('contagem de buffers do MKG1 do lote diverge do manifesto')
    por_nome = {linha[0]: i for i, linha in enumerate(ml)}
    if len(por_nome) != len(ml):
        erros.append('nome repetido no manifesto do lote')
    origens = []
    for prefixo in prefixos:
        nb, s = ler_binario(Path(str(prefixo) + '.mkg1').read_bytes())
        m = ler_manifesto(str(prefixo) + '.tsv')
        if nb != len(m):
            erros.append('contagem de buffers do MKG1 diverge do manifesto: %s' % prefixo)
        origens.append((m, s))
    if ml[:len(origens[0][0])] != origens[0][0]:
        erros.append('buffers do B1 da sequência 0 mudaram de id ou de contrato no lote')
    mapas, esperados = [], set()
    for k, (m, _) in enumerate(origens):
        mapa = []
        for nome, dtype, cat, elem in m:
            alvo = nome if comum(cat, nome) or k == 0 else 'lote%d.%s' % (k, nome)
            j = por_nome.get(alvo)
            if j is None or ml[j][1:] != (dtype, cat, elem):
                erros.append('buffer ausente ou divergente na sequência %d: %s' % (k, alvo))
                j = -1
            mapa.append(j)
            esperados.add(alvo)
        mapas.append(mapa)
    if len(ml) != len(esperados):
        erros.append('buffers no lote: %d, esperados %d' % (len(ml), len(esperados)))
    tl = registros(sl['tarefas'], PALAVRAS_TAREFA)
    al, pl, dl = registros(sl['acessos'], PALAVRAS_ACESSO), registros(sl['parametros'], 3), sl['dependencias']
    total = sum(len(s['tarefas']) // PALAVRAS_TAREFA - 1 for _, s in origens) + 1
    conferidas = 0
    if len(tl) != total:
        erros.append('tarefas no lote: %d, esperadas %d' % (len(tl), total))
        return {'aprovado': False, 'sequencias': n, 'tarefas_lote': len(tl), 'tarefas_conferidas': 0,
                'buffers_lote': len(ml), 'erros': erros[:50]}
    tamanhos = [len(s['tarefas']) // PALAVRAS_TAREFA - 1 for _, s in origens]
    deps_fim = set()
    for k, (m, s) in enumerate(origens):
        t1 = registros(s['tarefas'], PALAVRAS_TAREFA)
        a1, p1, d1 = registros(s['acessos'], PALAVRAS_ACESSO), registros(s['parametros'], 3), s['dependencias']
        pos = [posicao_esperada(tamanhos, ordem, k, i) for i in range(tamanhos[k])]
        for i in range(tamanhos[k]):
            if len(erros) > 50:
                break
            r1, rl = t1[i], tl[pos[i]]
            if (r1[1:7] != rl[1:7] or r1[8] != rl[8] or r1[10] != rl[10] or r1[12] != rl[12]
                    or r1[13:20] != rl[13:20] or rl[0] != pos[i]):
                erros.append('registro diverge: sequência %d tarefa %d' % (k, i))
                continue
            if p1[r1[11]:r1[11] + r1[12]] != pl[rl[11]:rl[11] + rl[12]]:
                erros.append('parâmetros divergem: sequência %d tarefa %d' % (k, i))
            for x, y in zip(a1[r1[9]:r1[9] + r1[10]], al[rl[9]:rl[9] + rl[10]]):
                if x[1:] != y[1:] or mapas[k][x[0]] != y[0]:
                    erros.append('acesso diverge: sequência %d tarefa %d' % (k, i))
                    break
            if [pos[d] for d in d1[r1[7]:r1[7] + r1[8]]] != dl[rl[7]:rl[7] + rl[8]]:
                erros.append('dependências divergem: sequência %d tarefa %d' % (k, i))
            conferidas += 1
        f1 = t1[-1]
        deps_fim.update(pos[d] for d in d1[f1[7]:f1[7] + f1[8]])
    fl = tl[-1]
    if tl[-1][1] != registros(origens[0][1]['tarefas'], PALAVRAS_TAREFA)[-1][1] or fl[10] != 0 \
            or dl[fl[7]:fl[7] + fl[8]] != sorted(deps_fim):
        erros.append('FIM final diverge')
    dono = {}
    for k in range(n):
        for i in range(tamanhos[k]):
            rl = tl[posicao_esperada(tamanhos, ordem, k, i)]
            for y in al[rl[9]:rl[9] + rl[10]]:
                nome, _, cat, _ = ml[y[0]]
                if comum(cat, nome):
                    if y[1] & GRAVAR:
                        erros.append('buffer comum gravado: %s (sequência %d tarefa %d)' % (nome, k, i))
                    continue
                if dono.setdefault(y[0], k) != k:
                    erros.append('buffer %s tocado pelas sequências %d e %d' % (nome, dono[y[0]], k))
                    break
    return {'aprovado': not erros, 'sequencias': n, 'ordem': ordem, 'tarefas_b1': [nt + 1 for nt in tamanhos],
            'tarefas_lote': len(tl), 'tarefas_conferidas': conferidas, 'buffers_b1': [len(m) for m, _ in origens],
            'buffers_lote': len(ml),
            'entradas_comuns': sorted(x[0] for x in ml if x[2] == 'entrada' and comum(x[2], x[0])),
            'erros': erros[:50]}


def main(argv=None):
    """CLI do laudo.

    @param argv: argumentos (None = sys.argv)
    @return: int 0 aprovado, 1 reprovado
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--raiz-gerador', type=Path, required=True)
    p.add_argument('--b1', type=Path, nargs='+', required=True)
    p.add_argument('--lote', type=Path, required=True)
    p.add_argument('--sequencias', type=int)
    p.add_argument('--ordem', choices=ORDENS, default='concatenada')
    p.add_argument('--json', type=Path)
    a = p.parse_args(argv)
    prefixos = prefixos_do_lote(a.b1, a.sequencias)
    laudo = qualificar(a.raiz_gerador, prefixos, a.lote, a.ordem)
    laudo.update(b1=[str(x) for x in prefixos], lote=str(a.lote))
    texto = json.dumps(laudo, ensure_ascii=False, indent=1)
    if a.json:
        a.json.write_text(texto + '\n', encoding='utf8')
    print(texto)
    return 0 if laudo['aprovado'] else 1


if __name__ == '__main__':
    sys.exit(main())
