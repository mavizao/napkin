#!/usr/bin/env python3
"""Gera na CPU os programas do re-draft e do draft sem cabeça (microjanelas) num contexto dado.

Responsabilidades:
- carregar o gerar_mlongo.py desta pasta como módulo (mesmo carregamento do gerar_programas_contexto.py) e usar o
  preparar_importacao e o gravar_programa dele (MKG1 e TSV);
- fixar em 64 linhas a largura do up HC nos re-drafts (fixar_largura_up_producao) e restaurá-la antes do
  draft-m1-sem-cabeca;
- gerar redraft-m1 a redraft-m8, redraft-m16, redraft-m32 e redraft-m64 por gerar_redraft_mtp(tokens=M,
  contexto=CONTEXTO) e o draft-m1-sem-cabeca por gerar_draft_m1_sem_cabeca (contexto do CONTEXTO_QSA_395);
- gravar recibo-formas.json com os sha256 do que foi gerado.
@package napkin.programas.gerador.scripts.programas
@llmdoc Uso: python -I -B gerar_formas_redraft_contexto.py SAIDA CONTEXTO. Os programas destas formas não têm buffer
  do nível quente, então o S do Engram não entra aqui; o gerar_draft_m1_sem_cabeca fixa engram_slots=100000000 no
  gerar_grafo, sem efeito no programa recortado. Só descritores, sem GPU. A conferência com os programas publicados
  é feita por quem chama (`napkin programs`, contra os SHA-256 do molde).
"""
import hashlib
import json
from pathlib import Path
import runpy
import sys

FERRAMENTAS = Path(__file__).resolve().parent
FORMAS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64)
SEM_CABECA = 'draft-m1-sem-cabeca'


def sha(caminho):
    """SHA-256 de um arquivo.

    @param caminho: Path
    @return: str hexadecimal
    """
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def fixar_largura_up_producao():
    """Fixa em 64 linhas a largura do up+mistura HC W8A16 nos re-drafts.

    @return: função sem argumentos que restaura a largura original (chamada antes do draft-m1-sem-cabeca, que só sai
      igual ao publicado com a largura original)
    @throws RuntimeError: gerador sem largura_up_hc_395 ou com largura padrão diferente de 64
    @llmdoc Os re-drafts publicados usam 64 linhas em todo M; o gerador usa 128 linhas no M 4 (HC395_LARGURA_UP_M4,
      do verify). O emitir_mix_hc_w8a16_395 lê largura_up_hc_395 do módulo a cada chamada; trocá-la pela largura
      padrão reproduz o redraft-m4 publicado sem mexer nas demais formas (já em 64). Os bits são iguais em qualquer
      largura múltipla de 4.
    """
    from runtime import norma_hc_atom_mi300 as norma
    if not hasattr(norma, 'largura_up_hc_395') or norma.HC395_LARGURA_UP != 64:
        raise RuntimeError('gerador sem largura_up_hc_395 ou com largura padrão diferente de 64')
    original = norma.largura_up_hc_395
    norma.largura_up_hc_395 = lambda m: norma.HC395_LARGURA_UP
    return lambda: setattr(norma, 'largura_up_hc_395', original)


def gerar(saida, contexto):
    """Gera e grava as 12 formas.

    @param saida: diretório novo
    @param contexto: contexto do re-draft e dos planos QSA do draft-m1-sem-cabeca
    @return: dict nome -> recibo do gravar_programa
    @throws RuntimeError: runtime importado de fora da raiz do gerador (preparar_importacao)
    @llmdoc O carregar_mlongo do gerar_programas_contexto.py já chama o preparar_importacao e configura o contexto
        da QSA (configurar_contexto_qsa_395).
    """
    contexto_mod = runpy.run_path(str(FERRAMENTAS / 'gerar_programas_contexto.py'))
    mlongo = contexto_mod['carregar_mlongo'](contexto)
    restaurar_largura = fixar_largura_up_producao()
    from runtime.redraft_mtp_395 import gerar_redraft_mtp
    from runtime.draft_m1_sem_cabeca_395 import gerar_draft_m1_sem_cabeca
    recibos = {}
    for m in FORMAS:
        nome = 'redraft-m%d' % m
        recibos[nome] = mlongo.gravar_programa(gerar_redraft_mtp(tokens=m, contexto=contexto), saida / nome)
        print(nome, recibos[nome]['mkg1_sha256'][:16], flush=True)
    restaurar_largura()
    recibos[SEM_CABECA] = mlongo.gravar_programa(gerar_draft_m1_sem_cabeca(), saida / SEM_CABECA)
    print(SEM_CABECA, recibos[SEM_CABECA]['mkg1_sha256'][:16], flush=True)
    return recibos


def principal(argv):
    """Gera e grava o recibo.

    @param argv: argumentos sem o nome do script
    @return: 0
    @throws ValueError: uso inválido
    """
    if len(argv) != 2:
        raise ValueError(__doc__)
    saida, contexto = Path(argv[0]), int(argv[1])
    saida.mkdir(parents=True, exist_ok=False)
    recibos = gerar(saida, contexto)
    recibo = {'contexto': contexto, 'programas': {}}
    for nome, r in recibos.items():
        atual = {ext: sha((saida / nome).with_suffix(ext)) for ext in ('.mkg1', '.tsv')}
        recibo['programas'][nome] = {**atual, 'bytes': r['mkg1_bytes']}
        print(nome, 'gerado', flush=True)
    (saida / 'recibo-formas.json').write_text(json.dumps(recibo, indent=1, ensure_ascii=False) + '\n',
                                               encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(principal(sys.argv[1:]))
