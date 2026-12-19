#!/usr/bin/env python3
"""Gera na CPU os programas B1 de serve (decode, verify, draft, publicação e redraft podados) num contexto dado.

Responsabilidades:
- carregar como módulo o gerar_mlongo.py desta pasta (molde de âncoras) com o contexto pedido nos planos QSA do alvo
  (CONTEXTO_QSA_395) e passar o mesmo contexto ao principal dele (--contexto), que o usa no redraft;
- gerar decode-m1-conferencia, draft-passo-m1, verify-m4, publicar-m4, draft-passo-m1x3 e draft-passo-m1x3-r1..r3;
- aplicar a poda da cabeça de N = 69760 (montar_programa_podado desta pasta) ao draft-passo-m1x3 (que vira
  draft-passo-m1x3-podada) e aos r1..r3;
- gravar recibo-programas.json com sha256, bytes, tarefas e buffers.
@package napkin.programas.gerador.scripts.programas
@llmdoc Uso: python -I -B gerar_programas_contexto.py SAIDA CONTEXTO [--engram-slots S] (S do nível quente em toda
  forma do gerar_grafo; sem ele, o padrão do emissor). CONTEXTO vale para os programas do alvo (decode, verify,
  draft, pelo CONTEXTO_QSA_395) e para o redraft (gerar_redraft_mtp). Só descritores, sem GPU. A conferência com os
  programas publicados é feita por quem chama (`napkin programs`, contra os SHA-256 do molde). N = 69760 e as 171
  partes são a forma da cabeça podada do draft (recorte do vocabulário), não dimensões do modelo. Os TSV saem com
  `\\n` em qualquer sistema, para os bytes não dependerem do Windows.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

PASTA = Path(__file__).resolve().parent
MLONGO = PASTA / 'gerar_mlongo.py'
PODADA = PASTA
N_PODADA, PARTES_PODADA = 69760, 171
# Programas finais do B1 (os quatro últimos saem da poda, em n69760/).
PROGRAMAS = ('decode-m1-conferencia', 'draft-passo-m1', 'verify-m4', 'publicar-m4', 'draft-passo-m1x3-podada',
             'draft-passo-m1x3-r1', 'draft-passo-m1x3-r2', 'draft-passo-m1x3-r3')


def sha(caminho):
    """SHA-256 de um arquivo.

    @param caminho: Path
    @return: str hexadecimal
    """
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def carregar_mlongo(contexto):
    """Carrega o gerar_mlongo.py como módulo e fixa o contexto dos planos QSA do alvo.

    @param contexto: T por vaga (CONTEXTO_QSA_395; o redraft recebe o mesmo T pelo --contexto do principal do módulo)
    @return: módulo carregado
    @throws ValueError: contexto recusado por configurar_contexto_qsa_395
    @llmdoc O preparar_importacao põe a raiz do gerador no sys.path antes de configurar o contexto da QSA; chamá-lo de
        novo (principal, fixar_engram_slots) só repete a inserção e o _exportar_alvo. O --contexto do principal do
        gerar_mlongo repete o configurar_contexto_qsa_395 com o mesmo T e o passa ao gerar_redraft_mtp.
    """
    spec = importlib.util.spec_from_file_location('gerar_mlongo', MLONGO)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    modulo.preparar_importacao()
    from runtime.qsa_composto_u4_mi300 import configurar_contexto_qsa_395
    configurar_contexto_qsa_395(contexto)
    return modulo


def fixar_engram_slots(mlongo, slots):
    """Faz o gerar_grafo do gerador importado receber engram_slots=slots em toda forma.

    @param mlongo: módulo gerar_mlongo carregado
    @param slots: S do nível quente (linhas FP8 de 160 B)
    @return: None
    @throws RuntimeError: runtime importado de fora da raiz pedida (conferido pelo preparar_importacao)
    @llmdoc O gerar_mlongo importa gerar_grafo dentro do principal(), depois do preparar_importacao; aqui a
        importação é feita antes e o atributo do módulo é trocado por um embrulho com o S fixo. Equivale ao
        --engram-slots do programa_estatico_alvo.
    """
    mlongo.preparar_importacao()
    import runtime.programa_estatico_alvo as alvo
    original = alvo.gerar_grafo

    def gerar_com_slots(alvo_nome, forma, **opcoes):
        """Chama o gerar_grafo original com engram_slots fixo.

        @param alvo_nome: alvo (gfx1151)
        @param forma: forma do programa
        @param opcoes: demais argumentos nomeados
        @return: (Grafo, metadados) do gerar_grafo
        @throws ValueError: engram_slots pedido pelo chamador com outro valor
        @llmdoc O próprio gerar_grafo se chama de novo (verify e draft montam o decode-m1-draft) repassando o
            engram_slots que recebeu; só um valor diferente do fixado é recusado.
        """
        pedido = opcoes.pop('engram_slots', slots)
        if pedido != slots:
            raise ValueError('engram_slots %r pedido pelo chamador, fixado em %d' % (pedido, slots))
        return original(alvo_nome, forma, engram_slots=slots, **opcoes)

    alvo.gerar_grafo = gerar_com_slots


def podar(saida):
    """Aplica a poda da cabeça de N = 69760 ao draft unido e aos três redrafts gerados em `saida`.

    @param saida: diretório com draft-passo-m1x3*.mkg1/.tsv
    @return: dict nome -> recibo do montar_programa_podado
    @throws ValueError: contagem ou conferência divergente
    """
    sys.path.insert(0, str(PODADA))
    import montar_programa_podado as mp
    mp.FORMAS[N_PODADA] = PARTES_PODADA
    mp.configurar(N_PODADA)
    recibos = {}
    for origem, nome in (('draft-passo-m1x3', 'draft-passo-m1x3-podada'), ('draft-passo-m1x3-r1', None),
                         ('draft-passo-m1x3-r2', None), ('draft-passo-m1x3-r3', None)):
        nome = nome or origem
        nb, secoes = mp.ler_binario((saida / (origem + '.mkg1')).read_bytes())
        manifesto = mp.ler_manifesto(saida / (origem + '.tsv'))
        if nb != len(manifesto):
            raise ValueError('%s: manifesto e MKG1 com contagens de buffer diferentes' % origem)
        tarefas = mp.decodificar(secoes)
        novas, novo_manifesto, velho_novo = mp.montar(tarefas, manifesto)
        binario = mp.serializar(novas, len(novo_manifesto))
        recibo = mp.conferir(binario, novo_manifesto, tarefas, velho_novo)
        destino = saida / 'n69760'
        destino.mkdir(exist_ok=True)
        (destino / (nome + '.mkg1')).write_bytes(binario)
        with open(destino / (nome + '.tsv'), 'w', encoding='utf-8', newline='\n') as arquivo:
            for m in novo_manifesto:
                arquivo.write('%d\t%s\t%s\t%s\t%d\n' % m)
        recibos[nome] = recibo
    return recibos


def principal(argv):
    """Gera, poda e grava o recibo.

    @param argv: argumentos sem o nome do script
    @return: 0
    @throws ValueError: uso inválido
    """
    slots = int(argv[3]) if len(argv) == 4 and argv[2] == '--engram-slots' else None
    if len(argv) < 2 or not (len(argv) == 2 or slots):
        raise ValueError(__doc__)
    saida, contexto = Path(argv[0]), int(argv[1])
    saida.mkdir(parents=True, exist_ok=False)
    mlongo = carregar_mlongo(contexto)
    if slots:
        fixar_engram_slots(mlongo, slots)
    # draft-passo-m1x3 entra só como base do --redraft (o gerar_mlongo o gera e o grava antes das junções)
    mlongo.principal([str(saida), 'decode-m1-conferencia,draft-passo-m1,verify-m4,publicar-m4',
                      '--contexto', str(contexto), '--redraft', 'draft-passo-m1x3:1,2,3'])
    podas = podar(saida)
    finais = {n: (saida / 'n69760' / n if n in podas else saida / n) for n in PROGRAMAS}
    recibo = {'contexto_redraft': contexto, 'engram_slots': slots or 'padrao_do_emissor', 'podas': podas,
              'programas': {}}
    for nome, caminho in finais.items():
        r = {ext: sha(caminho.with_suffix(ext)) for ext in ('.mkg1', '.tsv')}
        r['bytes'] = caminho.with_suffix('.mkg1').stat().st_size
        recibo['programas'][nome] = r
        print(nome, 'gerado', r['.mkg1'][:16], flush=True)
    (saida / 'recibo-programas.json').write_text(json.dumps(recibo, indent=1, ensure_ascii=False) + '\n',
                                                  encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(principal(sys.argv[1:]))
