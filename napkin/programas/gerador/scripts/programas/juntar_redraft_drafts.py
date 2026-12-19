"""Gera os programas `draft-passo-m1x3-r<k>`: o re-draft M=k e os três drafts unidos num MKG1 só (s2-redraft-gpu).

O gerar_mlongo.py desta pasta carrega `juntar_redraft_drafts`; a raiz do gerador é a pasta `gerador`.

Responsabilidades:
- regenerar, com o gerador da árvore e um só contexto (o dos planos QSA do draft, por configurar_contexto_qsa_395, e
  o do re-draft), o `draft-passo-m1x3` e os `redraft-m<k>` (k = 1..3) e gravá-los no diretório dos regenerados, com
  os sha256 no recibo; este roteiro não compara nada com os arquivos de produção (a conferência contra uma âncora é
  o --ancora do gerar_mlongo.py ou o --ancorar do gerar_programas_contexto.py);
- juntar cada `redraft-m<k>` com o `draft-passo-m1x3` (`juntar_redraft_drafts`): as tarefas do re-draft vêm primeiro,
  com as dependências de origem; as dos drafts vêm depois, com as dependências de origem renumeradas e as arestas de
  conflito com o re-draft nos estados compartilhados (KV do MTP);
- gravar MKG1 e manifesto TSV de cada programa juntado, os grupos cooperativos dele (JSON, para a emulação de
  ordens da prova; o MKG1 não os carrega) e um recibo JSON com os sha256 e as contagens.

Uso: python3 -I -B juntar_redraft_drafts.py <diretório de saída> <diretório dos regenerados> <contexto>

@package napkin.programas.gerador.scripts.programas
@llmdoc Só descritores, sem GPU. Os buffers dos drafts mantêm os ids de produção (0..Nd−1), e os do re-draft que não
    são compartilhados (pesos e estados de mesmo nome e contrato) entram depois, com os nomes de RENOMEAR ou o prefixo
    `redraft::`. Toda tarefa sai palavra a palavra igual à de origem (opcode, parâmetros, acessos), só com os ids
    renumerados. A partição dos grupos cooperativos sobre o KV fica: re-draft na instância 0 e d1..d3 nas 1..3, a
    mesma que o host deriva das arestas diretas.
"""
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

FORMAS = (1, 2, 3)
# Entradas do re-draft com nome próprio no programa juntado (nome no gerador -> nome final, que passa direto pelo
# nome_manifesto_395): os nomes de origem colidiriam com as entradas da d1.
RENOMEAR = {'target.greedy': 'global.redraft.argmax',
            'model.hyper_connection_mixer.hyper_input': 'global.redraft.hyper_input',
            'draft::d1::qsa_w8a16.comprimentos': 'global.redraft.qsa.comprimentos'}


def sha(dados):
    """SHA-256 em hexadecimal.

    @param dados: bytes
    @return: str
    """
    return hashlib.sha256(dados).hexdigest()


def contrato(b):
    """Contrato de um buffer para o compartilhamento por nome.

    @param b: Buffer
    @return: tuple (forma, dtype, categoria, resolucao, origem)
    """
    return (tuple(b.forma), b.dtype, b.categoria, b.resolucao, b.origem)


def conflita(a, c):
    """Se dois acessos ao mesmo buffer conflitam (faixas sobrepostas e algum grava).

    @param a: Acesso
    @param c: Acesso
    @return: bool
    """
    from grafo.descritores import Modo
    return (a.buffer == c.buffer and a.inicio < c.fim and c.inicio < a.fim
            and bool((int(a.modo) | int(c.modo)) & int(Modo.GRAVAR)))


def juntar_redraft_drafts(g_r, g_d, k):
    """Programa juntado: re-draft M=k seguido dos três drafts unidos, com a ordem do KV de hoje.

    @param g_r: Grafo do redraft-m<k> (gerar_redraft_mtp)
    @param g_d: Grafo do draft-passo-m1x3 (gerar_grafo)
    @param k: linhas do re-draft
    @return: (Grafo validado, dict de contagens e do mapa de buffers)
    @throws KeyError: g_r sem o metadado `contexto` (não saiu do gerar_redraft_mtp)
    @throws ValueError: peso/estado de mesmo nome com contrato divergente (por exemplo, o draft gerado com outro
        contexto da QSA que o re-draft), nome final repetido, FIM fora do fim ou grafo recusado por
        grafo.validacao.validar
    @llmdoc Compartilha só pesos e estados de mesmo nome e contrato (os quatro caches QSA, como o host já faz entre os
        dois programas) e a tabela de páginas, se tiver o mesmo contrato. A aresta cruzada sai de toda tarefa do
        re-draft com acesso que conflita com um acesso da tarefa dos drafts num buffer compartilhado mutável: é a
        regra RAW/WAR/WAW do Construtor, aplicada como se os drafts fossem emitidos depois do re-draft. O metadado
        `contexto_redraft` do programa juntado é o `contexto` com que o gerar_redraft_mtp emitiu o g_r.
    """
    from grafo.descritores import Grafo, Opcode, Tarefa
    from grafo.validacao import validar
    if g_r.tarefas[-1].opcode != Opcode.FIM or g_d.tarefas[-1].opcode != Opcode.FIM:
        raise ValueError('Programas de origem sem FIM no fim')
    contexto = g_r.metadados['contexto']
    por_nome = {b.nome: b for b in g_d.buffers}
    buffers = list(g_d.buffers)
    mapa, compartilhados = {}, []
    for b in g_r.buffers:
        par = por_nome.get(b.nome)
        if par is not None and b.categoria in ('peso', 'estado', 'entrada') and b.nome not in RENOMEAR:
            if contrato(par) != contrato(b):
                if b.categoria in ('peso', 'estado'):
                    raise ValueError('Peso/estado de mesmo nome com contrato divergente: %s (re-draft com contexto %d; '
                                     'o draft tem de sair com o mesmo contexto da QSA)' % (b.nome, contexto))
            else:
                mapa[b.id] = par.id
                compartilhados.append(b.nome)
                continue
        if b.nome in RENOMEAR:
            nome = RENOMEAR[b.nome]
        elif b.nome == 'target.qsa_w8a16.tabela':  # o host acha as tabelas pelo sufixo `.qsa.tabela`
            nome = 'global.redraft.qsa.tabela'
        elif b.nome.startswith('draft::d1::'):
            nome = 'redraft::' + b.nome[len('draft::d1::'):]
        else:
            nome = 'redraft::' + b.nome
        if nome in por_nome or any(x.nome == nome for x in buffers):
            raise ValueError('Nome final repetido: %s' % nome)
        mapa[b.id] = len(buffers)
        buffers.append(replace(b, id=len(buffers), nome=nome))
    mutaveis = {mapa[b.id] for b in g_r.buffers if mapa[b.id] < len(g_d.buffers)
                and g_d.buffers[mapa[b.id]].categoria not in ('peso', 'entrada')}
    R = len(g_r.tarefas) - 1
    tarefas = []
    for t in g_r.tarefas[:-1]:
        tarefas.append(replace(t, acessos=tuple(replace(a, buffer=mapa[a.buffer]) for a in t.acessos)))
    acessos_r = [(t.id, a) for t in tarefas for a in t.acessos if a.buffer in mutaveis]
    cruzadas = 0
    for t in g_d.tarefas[:-1]:
        extra = set()
        for a in t.acessos:
            if a.buffer in mutaveis:
                extra.update(u for u, c in acessos_r if conflita(a, c))
        cruzadas += len(extra)
        deps = tuple(sorted(extra)) + tuple(d + R for d in t.dependencias)
        tarefas.append(replace(t, id=t.id + R, dependencias=deps))
    tarefas.append(Tarefa(len(tarefas), 'fim', Opcode.FIM, dependencias=tuple(range(len(tarefas)))))
    grupos = tuple(replace(m, tarefa=m.tarefa, buffer=mapa[m.buffer], instancia=0) for m in g_r.grupos_cooperativos)
    grupos += tuple(replace(m, tarefa=m.tarefa + R) for m in g_d.grupos_cooperativos)
    g = Grafo(buffers, tarefas, {**g_d.metadados, 'programa': 'draft-passo-m1x3-r%d' % k, 'redraft_M': k,
                                 'redraft_tarefas': R, 'contexto_redraft': contexto}, grupos)
    validar(g)
    pais = max(len(t.dependencias) for t in tarefas[:-1])
    return g, dict(k=k, tarefas=len(tarefas), tarefas_redraft=R, tarefas_drafts=len(g_d.tarefas) - 1,
                   buffers=len(buffers), buffers_drafts=len(g_d.buffers), compartilhados=compartilhados,
                   arestas_cruzadas=cruzadas, pais_maximos_fora_fim=pais,
                   renomeados={g_r.buffers[i].nome: buffers[j].nome for i, j in mapa.items() if j >= len(g_d.buffers)})


def gravar_programa(g, destino):
    """MKG1 e manifesto TSV.

    @param g: Grafo
    @param destino: caminho sem extensão
    @return: dict com os sha256
    """
    from grafo.abi import serializar
    from runtime.programa_estatico_alvo import gravar_manifesto_395
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    mkg1 = serializar(g)
    destino.with_suffix('.mkg1').write_bytes(mkg1)
    r = gravar_manifesto_395(g, destino.with_suffix('.tsv'))
    return dict(mkg1_sha256=sha(mkg1), manifesto_sha256=r['manifesto_sha256'], tarefas=len(g.tarefas),
                buffers=len(g.buffers))


def principal(argv):
    """Regenera, junta, grava e imprime o recibo.

    @param argv: argumentos sem o nome do script (saída, regenerados, contexto)
    @return: None
    @throws ValueError: uso inválido ou contexto recusado por configurar_contexto_qsa_395
    @llmdoc O mesmo contexto vai ao configurar_contexto_qsa_395 (planos QSA do draft-passo-m1x3) e ao
        gerar_redraft_mtp, para os caches QSA do MTP saírem com o mesmo contrato nos dois programas.
    """
    if len(argv) != 3:
        raise ValueError(__doc__)
    saida, regenerados, contexto = Path(argv[0]), Path(argv[1]), int(argv[2])
    from runtime.programa_estatico_alvo import _exportar_alvo, gerar_grafo
    _exportar_alvo('gfx1151')
    from runtime.qsa_composto_u4_mi300 import configurar_contexto_qsa_395
    configurar_contexto_qsa_395(contexto)
    from runtime.redraft_mtp_395 import gerar_redraft_mtp
    g_d, _ = gerar_grafo('gfx1151', 'draft-passo-m1x3')
    recibo = {'contexto': contexto,
              'draft-passo-m1x3': gravar_programa(g_d, regenerados / 'draft-passo-m1x3')}
    for k in FORMAS:
        g_r = gerar_redraft_mtp(tokens=k, contexto=contexto)
        recibo['redraft-m%d' % k] = gravar_programa(g_r, regenerados / ('redraft-m%d' % k))
        g, contas = juntar_redraft_drafts(g_r, g_d, k)
        contas.update(gravar_programa(g, saida / ('draft-passo-m1x3-r%d' % k)))
        grupos = [[m.tarefa, m.buffer, m.chave, m.instancia, m.item_inicio, m.item_fim, m.total]
                  for m in g.grupos_cooperativos]
        (saida / ('draft-passo-m1x3-r%d.grupos.json' % k)).write_text(json.dumps(grupos))
        recibo['draft-passo-m1x3-r%d' % k] = contas
    (saida / 'recibo-programas.json').write_text(json.dumps(recibo, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(recibo, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    principal(sys.argv[1:])
