"""Gera na CPU os programas estáticos (MKG1 + manifesto TSV) do gfx1151 e confere as âncoras.

A raiz do gerador é a pasta `gerador` (dois níveis acima desta pasta) e a junção da A4 é o juntar_redraft_drafts.py
desta pasta.

Responsabilidades:
- importar o gerador da própria árvore;
- gerar as formas pedidas por `programa_estatico_alvo.gerar_grafo('gfx1151', forma)` e gravar MKG1 + TSV;
- gerar as variantes fundidas da A4 (`<draft>-r<k>`: re-draft M=k seguido dos drafts unidos), com a junção do
  juntar_redraft_drafts.py (origem s2-redraft-gpu/scripts/gerar_programas.py), carregada desse arquivo;
- com --contexto T, usar o mesmo T nos planos QSA das formas (configurar_contexto_qsa_395) e no re-draft
  (gerar_redraft_mtp); --redraft sem --contexto é recusado;
- conferir, quando pedido, o sha256 de cada programa contra o arquivo de produção (âncora) e recusar se divergir;
- gravar um recibo JSON com sha256, bytes, tarefas e buffers de cada programa.

Uso:
  python3 -I -B gerar_mlongo.py <saída> forma[,forma...] [--contexto T] [--redraft <draft>:<k1,k2,..>]
      [--ancora forma=caminho ...] [--sufixo S]
  (forma = chave de FORMAS do gerador, com '-conferencia' para os logits F32; --contexto troca o CONTEXTO_QSA_395 da
  árvore e é obrigatório com --redraft; --ancora confere o .mkg1 e o .tsv de mesmo nome base; --sufixo vai no nome
  dos arquivos das formas, ex. '-anel16' com MK_GDN_ANEL_395=16).

@package napkin.programas.gerador.scripts.programas
@llmdoc Só descritores, sem GPU. O MKG1 sai de grafo.abi.serializar e o manifesto de gravar_manifesto_395, os mesmos
    caminhos do gerador de produção (programa_estatico_alvo.gravar sem o npz do plano, que o host não lê). A âncora
    divergente é recusa (exceção), nunca aviso.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

# Raiz do gerador importado: a própria árvore (scripts/programas/ fica dois níveis abaixo dela).
RAIZ_GERADOR = Path(__file__).resolve().parents[2]
JUNCAO_A4 = Path(__file__).resolve().parent / 'juntar_redraft_drafts.py'
# Sufixo da forma que pede o modo de conferência (logits F32) ao gerar_grafo (decode-m1-conferencia de produção).
CONFERENCIA = '-conferencia'


def sha(dados):
    """SHA-256 em hexadecimal.

    @param dados: bytes
    @return: str
    """
    return hashlib.sha256(dados).hexdigest()


def preparar_importacao():
    """Põe a raiz da árvore no começo do sys.path e fixa o alvo gfx1151.

    @return: None
    @throws RuntimeError: módulo `runtime` já importado de outro lugar (mistura com outra árvore)
    """
    sys.path.insert(0, str(RAIZ_GERADOR))
    import runtime
    origem = Path(runtime.__path__[0]).resolve()
    if origem != (RAIZ_GERADOR / 'runtime').resolve():
        raise RuntimeError('runtime importado de %s, não da árvore' % origem)
    from runtime.programa_estatico_alvo import _exportar_alvo
    _exportar_alvo('gfx1151')


def carregar_juncao_a4():
    """Carrega `juntar_redraft_drafts` do script da A4 sem deixar o RAIZ dele no sys.path.

    @return: função juntar_redraft_drafts(g_r, g_d, k)
    @throws RuntimeError: o script da A4 mudou o runtime importado
    @llmdoc O script da A4 insere a raiz da árvore no sys.path no import; aqui a inserção é desfeita logo depois e
        confere-se que o `runtime` em uso continua sendo o da árvore.
    """
    antes = list(sys.path)
    spec = importlib.util.spec_from_file_location('juncao_a4', JUNCAO_A4)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path[:] = antes
    import runtime
    if Path(runtime.__path__[0]).resolve() != (RAIZ_GERADOR / 'runtime').resolve():
        raise RuntimeError('A junção da A4 trocou o runtime importado')
    return mod.juntar_redraft_drafts


def gravar_programa(g, destino):
    """Grava MKG1 e manifesto TSV.

    @param g: Grafo
    @param destino: caminho sem extensão
    @return: dict com sha256, bytes, tarefas e buffers
    """
    from grafo.abi import serializar
    from runtime.programa_estatico_alvo import gravar_manifesto_395
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    mkg1 = serializar(g)
    destino.with_suffix('.mkg1').write_bytes(mkg1)
    r = gravar_manifesto_395(g, destino.with_suffix('.tsv'))
    return dict(mkg1_sha256=sha(mkg1), mkg1_bytes=len(mkg1), manifesto_sha256=r['manifesto_sha256'],
                manifesto_bytes=destino.with_suffix('.tsv').stat().st_size, tarefas=len(g.tarefas),
                buffers=len(g.buffers))


def conferir_ancora(recibo, caminho):
    """Confere o sha256 do MKG1 (e do TSV, se existir ao lado) contra o arquivo de produção.

    @param recibo: dict de gravar_programa
    @param caminho: caminho do .mkg1 de produção
    @return: dict com os sha256 de produção e o resultado
    @throws ValueError: sha256 divergente
    """
    caminho = Path(caminho)
    esperado = sha(caminho.read_bytes())
    r = dict(producao=str(caminho), producao_mkg1_sha256=esperado, mkg1_igual=esperado == recibo['mkg1_sha256'])
    tsv = caminho.with_suffix('.tsv')
    if tsv.exists():
        r['producao_manifesto_sha256'] = sha(tsv.read_bytes())
        r['manifesto_igual'] = r['producao_manifesto_sha256'] == recibo['manifesto_sha256']
    if not r['mkg1_igual'] or r.get('manifesto_igual') is False:
        raise ValueError('Âncora divergente: %s' % json.dumps(dict(recibo, **r), ensure_ascii=False))
    return r


def principal(argv):
    """Gera as formas e as variantes fundidas, confere as âncoras e grava o recibo.

    @param argv: argumentos (sem o nome do script)
    @return: 0
    @throws ValueError: argumento inválido, --redraft sem --contexto, contexto recusado por
        configurar_contexto_qsa_395 ou âncora divergente
    @llmdoc O contexto do re-draft e o dos planos QSA do draft vêm do mesmo --contexto: com contextos diferentes os
        caches QSA do MTP saem com contratos diferentes nos dois programas e a junção recusa.
    """
    if len(argv) < 2:
        raise ValueError(__doc__)
    saida, formas = Path(argv[0]), [f for f in argv[1].split(',') if f]
    redraft, ancoras, sufixo, contexto, i = {}, {}, '', None, 2
    while i < len(argv):
        if argv[i] == '--sufixo':
            sufixo = argv[i + 1]
        elif argv[i] == '--contexto':
            contexto = int(argv[i + 1])
        elif argv[i] == '--redraft':
            nome, ks = argv[i + 1].split(':')
            redraft[nome] = [int(k) for k in ks.split(',')]
        elif argv[i] == '--ancora':
            forma, caminho = argv[i + 1].split('=', 1)
            ancoras[forma] = caminho
        else:
            raise ValueError('Argumento desconhecido: %s' % argv[i])
        i += 2
    if redraft and contexto is None:
        raise ValueError('--redraft exige --contexto (o mesmo T nos planos QSA do draft e no re-draft)')
    preparar_importacao()
    if contexto is not None:
        from runtime.qsa_composto_u4_mi300 import configurar_contexto_qsa_395
        configurar_contexto_qsa_395(contexto)
    from runtime.programa_estatico_alvo import gerar_grafo
    recibo, grafos = {}, {}
    for forma in formas + [d for d in redraft if d not in formas]:
        base = forma[:-len(CONFERENCIA)] if forma.endswith(CONFERENCIA) else forma
        g, _ = gerar_grafo('gfx1151', base, conferencia=forma.endswith(CONFERENCIA))
        grafos[forma] = g
        recibo[forma] = gravar_programa(g, saida / (forma + sufixo))
        print(forma + sufixo, json.dumps(recibo[forma]), flush=True)
        if forma not in redraft:
            del grafos[forma], g
    if redraft:
        juntar = carregar_juncao_a4()
        from runtime.redraft_mtp_395 import gerar_redraft_mtp
        for nome, ks in redraft.items():
            for k in ks:
                g_r = gerar_redraft_mtp(tokens=k, contexto=contexto)
                g, contas = juntar(g_r, grafos[nome], k)
                if g.metadados.get('programa') != '%s-r%d' % (nome, k):
                    g = type(g)(g.buffers, g.tarefas, {**g.metadados, 'programa': '%s-r%d' % (nome, k)},
                                g.grupos_cooperativos)
                chave = '%s-r%d' % (nome, k)
                contas.update(gravar_programa(g, saida / chave))
                grupos = [[m.tarefa, m.buffer, m.chave, m.instancia, m.item_inicio, m.item_fim, m.total]
                          for m in g.grupos_cooperativos]
                (saida / (chave + '.grupos.json')).write_text(json.dumps(grupos))
                recibo[chave] = contas
                print(chave, json.dumps({x: contas[x] for x in ('mkg1_sha256', 'mkg1_bytes', 'tarefas')}), flush=True)
    for forma, caminho in ancoras.items():
        recibo[forma]['ancora'] = conferir_ancora(recibo[forma], caminho)
        print('ÂNCORA', forma, 'igual', flush=True)
    nome_recibo = saida / ('recibo-%s.json' % '+'.join(sorted(recibo))[:180])
    nome_recibo.write_text(json.dumps(recibo, indent=1, ensure_ascii=False), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(principal(sys.argv[1:]))
