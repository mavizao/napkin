"""Leitura, inspeção e escrita de programas MKG1 com manifesto TSV, para a frente LOTE-MOE-M8 (30/11/2026).

Responsabilidades:
- ler um MKG1 pelo leitor auditado do gerador (grafo.abi.ler_binario) e o manifesto TSV do host, e devolver as
  tarefas, as dependências, os acessos e os parâmetros de cada tarefa em listas Python;
- escrever um MKG1 a partir dessas listas (seções, CSR de filhos recalculado e releitura por ler_binario), no mesmo
  formato que o justapor_mkg1.py desta pasta grava;
- listar, para inspeção, as tarefas que tocam buffers cujo nome casa com um trecho (opcode, CORPO, cabeça, início,
  quantidade e cada acesso com modo e faixa).

Uso (inspeção): python3 -I mkg1_lote.py --raiz-gerador <árvore do gerador> --programa <prefixo sem extensão>
                --nome <trecho do nome do buffer> [--limite N]

@package napkin.programas.gerador.scripts.programas
@llmdoc Sem GPU e sem estimativa. As posições das palavras da tarefa são as de grafo.abi.tabelas: 0 id, 1 opcode,
    2 camada, 3 requisição, 4 cabeça, 5 início, 6 quantidade, 7/8 início e contagem das dependências, 9/10 dos
    acessos, 11/12 dos parâmetros, 14..19 flops, leitura e escrita em pares de 32 bits; o acesso tem 8 palavras
    (buffer, modo, início, quantidade e volume, os três em pares de 32 bits) e o parâmetro 3 (id, valor baixo e alto).
"""
import argparse
import struct
import sys
from pathlib import Path

NOMES_SECOES = ("tarefas", "dependencias", "acessos", "parametros", "filhos_offsets", "filhos_ids")
PARAMETRO_CORPO = 51  # Parametro.CORPO do grafo/abi.py
PARAMETRO_M = 1       # Parametro.M


def importar_abi(raiz):
    """Módulo grafo.abi da árvore do gerador.

    @param raiz: Path da árvore do gerador (contém grafo/abi.py)
    @return: módulo grafo.abi
    @throws ModuleNotFoundError: árvore sem grafo.abi
    @llmdoc Acrescenta a raiz ao sys.path uma vez; o leitor e as constantes são os do gerador que emitiu os programas.
    """
    if str(raiz) not in sys.path:
        sys.path.insert(0, str(raiz))
    import grafo.abi as abi
    return abi


def ler_manifesto(caminho):
    """Linhas do manifesto TSV do host.

    @param caminho: Path do TSV
    @return: list de listas [id, nome, dtype, categoria, elementos] como texto
    @throws ValueError: id fora de ordem ou linha malformada
    @llmdoc O mesmo contrato do ler_manifesto de justapor_mkg1.py (ids 0..n−1 na ordem).
    """
    linhas = []
    for i, linha in enumerate(Path(caminho).read_text().splitlines()):
        partes = linha.split('\t')
        if len(partes) != 5 or int(partes[0]) != i:
            raise ValueError('manifesto malformado na linha %d: %r' % (i, linha))
        linhas.append(partes)
    return linhas


class Programa:
    """Programa MKG1 desmontado em listas por tarefa.

    @llmdoc tarefas[i] = 32 palavras (os campos 7..12 valem para a ordem original e são recalculados na escrita),
        deps[i] = ids das dependências, acessos[i] = listas de 8 palavras, parametros[i] = triplas; manifesto =
        linhas do TSV.
    """

    def __init__(self, tarefas, deps, acessos, parametros, manifesto):
        """@param tarefas: palavras por tarefa @param deps: dependências por tarefa @param acessos: acessos por tarefa
        @param parametros: parâmetros por tarefa @param manifesto: linhas do TSV
        @return: None
        """
        self.tarefas, self.deps, self.acessos, self.parametros, self.manifesto = (tarefas, deps, acessos,
                                                                                  parametros, manifesto)

    def parametro(self, i, pid):
        """Valor de um parâmetro da tarefa i, ou None.

        @param i: tarefa
        @param pid: id do parâmetro (grafo.abi.Parametro)
        @return: int ou None
        """
        for p in self.parametros[i]:
            if p[0] == pid:
                return p[1] | (p[2] << 32)
        return None

    def nome(self, buffer):
        """@param buffer: id do buffer @return: str nome no manifesto"""
        return self.manifesto[buffer][1]


def ler_programa(raiz, prefixo):
    """Lê MKG1 e manifesto de um prefixo.

    @param raiz: árvore do gerador
    @param prefixo: caminho sem .mkg1/.tsv
    @return: Programa
    @throws ValueError: MKG1 recusado por ler_binario ou contagem de buffers diferente do manifesto
    """
    abi = importar_abi(raiz)
    nbuf, s = abi.ler_binario(Path(str(prefixo) + '.mkg1').read_bytes())
    man = ler_manifesto(str(prefixo) + '.tsv')
    if nbuf != len(man):
        raise ValueError('%s: MKG1 com %d buffers e manifesto com %d' % (prefixo, nbuf, len(man)))
    pt, pa = abi.PALAVRAS_TAREFA, abi.PALAVRAS_ACESSO
    tw, dw, aw, qw = s['tarefas'], s['dependencias'], s['acessos'], s['parametros']
    tarefas, deps, acessos, parametros = [], [], [], []
    for i in range(0, len(tw), pt):
        t = tw[i:i + pt]
        tarefas.append(t)
        deps.append(dw[t[7]:t[7] + t[8]])
        acessos.append([aw[(t[9] + k) * pa:(t[9] + k + 1) * pa] for k in range(t[10])])
        parametros.append([qw[(t[11] + k) * 3:(t[11] + k + 1) * 3] for k in range(t[12])])
    return Programa(tarefas, deps, acessos, parametros, man)


def serializar(raiz, prog):
    """Bytes do MKG1 e texto do manifesto de um Programa (ids das tarefas = posição na lista).

    @param raiz: árvore do gerador
    @param prog: Programa com tarefas[i][0] == i e dependências entre ids válidos
    @return: (bytes, str)
    @throws ValueError: id fora de posição ou programa recusado por ler_binario na releitura
    @llmdoc Recalcula os campos 7..12 (offsets e contagens) e o CSR de filhos como justapor_mkg1.py e relê com
        ler_binario (que recusa ciclo, dependência duplicada, acesso e parâmetro inválidos).
    """
    abi = importar_abi(raiz)
    novas_t, novas_d, novos_a, novos_p = [], [], [], []
    for i, t0 in enumerate(prog.tarefas):
        if t0[0] != i:
            raise ValueError('tarefa %d fora de posição (id %d)' % (i, t0[0]))
        t = list(t0)
        t[7], t[8] = len(novas_d), len(prog.deps[i])
        t[9], t[10] = len(novos_a) // abi.PALAVRAS_ACESSO, len(prog.acessos[i])
        t[11], t[12] = len(novos_p) // 3, len(prog.parametros[i])
        novas_t.extend(t)
        novas_d.extend(prog.deps[i])
        for a in prog.acessos[i]:
            novos_a.extend(a)
        for p in prog.parametros[i]:
            novos_p.extend(p)
    filhos = [[] for _ in prog.tarefas]
    for i, d in enumerate(prog.deps):
        for x in d:
            filhos[x].append(i)
    offsets, ids = [0], []
    for f in filhos:
        ids.extend(f)
        offsets.append(len(ids))
    secoes = {'tarefas': novas_t, 'dependencias': novas_d, 'acessos': novos_a, 'parametros': novos_p,
              'filhos_offsets': offsets, 'filhos_ids': ids}
    cabecalho = struct.pack('<4sIII', b'MKG1', abi.VERSAO, len(secoes), len(prog.manifesto))
    offset = len(cabecalho) + len(secoes) * struct.calcsize('<24sQQ')
    diretorio, blocos = bytearray(), []
    for nome in NOMES_SECOES:
        palavras = secoes[nome]
        bloco = struct.pack('<%dI' % len(palavras), *palavras)
        diretorio += struct.pack('<24sQQ', nome.encode('ascii'), len(palavras), offset)
        blocos.append(bloco)
        offset += len(bloco)
    dados = b''.join([cabecalho, bytes(diretorio), *blocos])
    abi.ler_binario(dados)
    manifesto = ''.join('\t'.join(x) + '\n' for x in prog.manifesto)
    return dados, manifesto


def u64(lo, hi):
    """@param lo: palavra baixa @param hi: palavra alta @return: int de 64 bits"""
    return lo | (hi << 32)


def descrever_acesso(prog, a):
    """Texto de um acesso: nome, modo e faixa.

    @param prog: Programa
    @param a: 8 palavras do acesso
    @return: str
    """
    return '%s modo=%d inicio=%d quantidade=%d volume=%d' % (prog.nome(a[0]), a[1], u64(a[2], a[3]),
                                                              u64(a[4], a[5]), u64(a[6], a[7]))


def principal(argv=None):
    """CLI de inspeção: tarefas que tocam buffers cujo nome contém o trecho.

    @param argv: argumentos (None = sys.argv)
    @return: int 0
    @throws ValueError: programa inválido
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--raiz-gerador', type=Path, required=True)
    p.add_argument('--programa', type=Path, required=True)
    p.add_argument('--nome', required=True)
    p.add_argument('--limite', type=int, default=40)
    a = p.parse_args(argv)
    prog = ler_programa(a.raiz_gerador, a.programa)
    vistos = 0
    for i, t in enumerate(prog.tarefas):
        if not any(a.nome in prog.nome(x[0]) for x in prog.acessos[i]):
            continue
        print('tarefa=%d opcode=%d corpo=%s M=%s camada=%d cabeca=%d inicio=%d quantidade=%d deps=%d' % (
            i, t[1], prog.parametro(i, PARAMETRO_CORPO), prog.parametro(i, PARAMETRO_M),
            struct.unpack('<i', struct.pack('<I', t[2]))[0], struct.unpack('<i', struct.pack('<I', t[4]))[0],
            t[5], t[6], len(prog.deps[i])))
        for x in prog.acessos[i]:
            print('    ' + descrever_acesso(prog, x))
        vistos += 1
        if vistos >= a.limite:
            break
    return 0


if __name__ == '__main__':
    sys.exit(principal())
