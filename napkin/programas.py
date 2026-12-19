"""Geração na CPU dos programas estáticos do motor (`napkin programs <id> --context N [--batch]`), sem WSL nem bash.

Responsabilidades:
- ler do molde `models/engines/<id>.json` o contexto pedido, o tamanho do nível quente do Engram (`quente_linhas`) e
  se o contexto tem programas de lote;
- etapa B1: rodar `gerar_programas_contexto.py` (decode, verify, draft, publicação e os drafts unidos podados) e
  `gerar_formas_redraft_contexto.py` (as 12 formas do re-draft) e montar `programs\\b1-<N>` (raiz, `draft3\\` e
  `redraft\\`, 40 arquivos);
- etapa de lote: a partir do B1, montar `programs\\batch-<N>` (39 arquivos): o publicar-m4 justaposto (J2 e J3
  concatenados, J4 intercalado, cada um qualificado), as outras cinco formas por vagas direto do B1
  (`montar_J4_pesos.py --do-b1`) e os planos `plano-j2.tsv`, `plano-j3.tsv` e `plano-j4.tsv` que a DLL lê;
- conferir cada arquivo gerado contra o SHA-256 que o molde registra para ele.

@package napkin
@llmdoc Só CPU. O gerador fica em `napkin/programas/gerador` (sem `__init__.py`, para os nomes genéricos `grafo`,
        `modelo` e `runtime` não entrarem no `sys.path` da CLI) e lê as dimensões do modelo dos cabeçalhos de
        `kernels/native/gfx1151`, os mesmos que o build compila. Cada passo roda num subprocesso
        `python -X utf8 -I -B <script>`, porque os módulos do gerador mexem no estado global do processo
        (`MK_ALVO_GPU`, trocas de função em módulos importados); o modelo vai pela variável `MK395_MODELO`. Os logs
        de cada passo e os recibos ficam na pasta de trabalho `<saída>\\.programas-<N>`, apagada só quando tudo
        confere. Arquivo sem SHA-256 no molde (contexto que o molde não publica) é avisado, não comparado; arquivo
        com SHA-256 diferente é erro. Textos para a pessoa em inglês; identificadores em português.
"""

from __future__ import annotations

import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import pacote

GERADOR = Path(__file__).resolve().parent / "programas" / "gerador"
SCRIPTS = GERADOR / "scripts" / "programas"
# Formas do plano de lote, na ordem das linhas de plano-jN.tsv (caminho relativo à pasta do B1, sem extensão).
FORMAS_LOTE = ("verify-m4", "publicar-m4", "draft3/draft-passo-m1x3-podada", "draft3/draft-passo-m1x3-r1",
               "draft3/draft-passo-m1x3-r2", "draft3/draft-passo-m1x3-r3")
# Famílias da forma por vagas do lote (classe_por_vagas do montar_J4_pesos.py).
FAMILIAS_VAGAS = "gdn,qsa,hc,lm_head,podada_vagas,roteador,fc_draft,moe_vagas"
PROGRAMAS_B1_RAIZ = ("decode-m1-conferencia", "verify-m4", "draft-passo-m1", "publicar-m4")
PROGRAMAS_B1_DRAFT3 = ("draft-passo-m1x3-podada", "draft-passo-m1x3-r1", "draft-passo-m1x3-r2",
                       "draft-passo-m1x3-r3")
PROGRAMAS_B1_REDRAFT = ("draft-m1-sem-cabeca", "redraft-m1", "redraft-m2", "redraft-m3", "redraft-m4", "redraft-m5",
                        "redraft-m6", "redraft-m7", "redraft-m8", "redraft-m16", "redraft-m32", "redraft-m64")
EXTENSOES = (".mkg1", ".tsv")


def marcar(texto: str) -> None:
    """Imprime uma etapa com a hora local.

    @param texto Etapa.
    @return None
    """
    print(f"{datetime.datetime.now().strftime('%H:%M:%S')} {texto}", flush=True)


def rodar_passo(script: str, argumentos: list[str], modelo_id: str, log: Path) -> None:
    """Roda um script do gerador num subprocesso isolado, com o modelo no ambiente e a saída num log.

    @param script Nome do script em `gerador/scripts/programas`.
    @param argumentos Argumentos do script.
    @param modelo_id Id do catálogo (vai em `MK395_MODELO`).
    @param log Arquivo novo com a saída do passo.
    @return None
    @throws SystemExit Passo com código diferente de zero (a mensagem traz o fim do log).
    @llmdoc `-I` isola o processo do diretório atual e das variáveis PYTHON*; `-X utf8` fixa UTF-8 na leitura, na
            escrita e no console, para o resultado não depender da página de código do Windows.
    """
    ambiente = {**os.environ, "MK395_MODELO": modelo_id}
    ambiente.pop("MK_ALVO_GPU", None)
    with open(log, "x", encoding="utf-8") as saida:
        processo = subprocess.run([sys.executable, "-X", "utf8", "-I", "-B", str(SCRIPTS / script), *argumentos],
                                  stdout=saida, stderr=subprocess.STDOUT, env=ambiente, cwd=log.parent)
    if processo.returncode != 0:
        fim = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise SystemExit(f"{script} failed (code {processo.returncode}); last lines of {log}:\n" + "\n".join(fim))


def sha256(caminho: Path) -> str:
    """SHA-256 de um arquivo.

    @param caminho Arquivo.
    @return str Hex do SHA-256.
    """
    return pacote.sha256_arquivo(caminho)


def copiar_programa(origem: Path, destino: Path) -> None:
    """Copia o `.mkg1` e o `.tsv` de um programa.

    @param origem Caminho sem extensão na pasta gerada.
    @param destino Caminho sem extensão na pasta final.
    @return None
    @throws OSError Arquivo ausente.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    for extensao in EXTENSOES:
        shutil.copyfile(origem.with_suffix(extensao), destino.with_suffix(extensao))


def etapa_b1(modelo_id: str, contexto: int, quente_linhas: int, trabalho: Path, final: Path) -> None:
    """Gera os 40 arquivos do B1 de um contexto em `final`.

    @param modelo_id Id do catálogo.
    @param contexto Tokens por vaga.
    @param quente_linhas Linhas do nível quente do Engram (`--engram-slots`).
    @param trabalho Pasta de trabalho (recebe `geracao\\`, `formas\\` e os logs).
    @param final Pasta nova `programs\\b1-<N>`.
    @return None
    @throws SystemExit Passo do gerador com erro.
    """
    marcar(f"B1 context={contexto} hot_rows={quente_linhas}: decode, verify, draft and publish")
    rodar_passo("gerar_programas_contexto.py", [str(trabalho / "geracao"), str(contexto), "--engram-slots",
                                                str(quente_linhas)], modelo_id, trabalho / "geracao.log")
    marcar("B1: re-draft shapes")
    rodar_passo("gerar_formas_redraft_contexto.py", [str(trabalho / "formas"), str(contexto)], modelo_id,
                trabalho / "formas.log")
    for nome in PROGRAMAS_B1_RAIZ:
        copiar_programa(trabalho / "geracao" / nome, final / nome)
    for nome in PROGRAMAS_B1_DRAFT3:
        copiar_programa(trabalho / "geracao" / "n69760" / nome, final / "draft3" / nome)
    for nome in PROGRAMAS_B1_REDRAFT:
        copiar_programa(trabalho / "formas" / nome, final / "redraft" / nome)


def justapor(modelo_id: str, b1: Path, sequencias: int, saida: Path, ordem: str, laudo: Path, logs: Path) -> None:
    """Justapõe N cópias de um programa B1 e exige o laudo aprovado do qualificador com a mesma ordem.

    @param modelo_id Id do catálogo.
    @param b1 Programa B1 sem extensão.
    @param sequencias N.
    @param saida Programa novo sem extensão.
    @param ordem "concatenada" ou "intercalada".
    @param laudo JSON novo do qualificador.
    @param logs Pasta dos logs.
    @return None
    @throws SystemExit Justaposição ou qualificação com erro.
    """
    comum = ["--raiz-gerador", str(GERADOR), "--b1", str(b1), "--sequencias", str(sequencias), "--ordem", ordem]
    rodar_passo("justapor_mkg1.py", [*comum, "--saida", str(saida)], modelo_id, logs / f"{saida.name}.log")
    rodar_passo("qualificar_justaposto.py", [*comum, "--lote", str(saida), "--json", str(laudo)], modelo_id,
                logs / f"{saida.name}-qualificacao.log")


def escrever_plano(n: int, contexto: int, b1: Path, final: Path) -> None:
    """Grava `plano-j<n>.tsv`: cabeçalho `J<n>-<N>-v1` e uma linha por forma com os SHA-256 do B1 e do J<n>.

    @param n Vagas.
    @param contexto Tokens por vaga.
    @param b1 Pasta do B1.
    @param final Pasta do lote.
    @return None
    @throws OSError Programa ausente.
    @llmdoc A DLL pula o cabeçalho e lê só o nome da forma; os SHA-256 ficam como registro. Fim de linha `\\n`.
    """
    linhas = [f"J{n}-{contexto}-v1\n"]
    for origem in FORMAS_LOTE:
        nome = origem.rsplit("/", 1)[-1]
        somas = [sha256((b1 / origem).with_suffix(e)) for e in EXTENSOES]
        somas += [sha256((final / f"{nome}-j{n}").with_suffix(e)) for e in EXTENSOES]
        linhas.append("\t".join([nome, *somas]) + "\n")
    with open(final / f"plano-j{n}.tsv", "x", encoding="ascii", newline="\n") as arquivo:
        arquivo.writelines(linhas)


def etapa_lote(modelo_id: str, contexto: int, b1: Path, trabalho: Path, final: Path) -> None:
    """Gera os 39 arquivos do lote (2, 3 e 4 vagas) de um contexto em `final`, a partir do B1.

    @param modelo_id Id do catálogo.
    @param contexto Tokens por vaga.
    @param b1 Pasta `programs\\b1-<N>`.
    @param trabalho Pasta de trabalho (recebe `qualificacao\\` e os logs).
    @param final Pasta nova `programs\\batch-<N>`.
    @return None
    @throws SystemExit Passo do gerador com erro.
    @llmdoc O publicar-m4 sai pela justaposição (J2 e J3 concatenados, J4 intercalado); as outras cinco formas, pela
            forma por vagas de todas as famílias de FAMILIAS_VAGAS, direto do B1.
    """
    qualificacao = trabalho / "qualificacao"
    qualificacao.mkdir()
    final.mkdir(parents=True)
    marcar(f"batch context={contexto}: publicar-m4 J2, J3 and J4")
    for n in (2, 3):
        justapor(modelo_id, b1 / "publicar-m4", n, final / f"publicar-m4-j{n}", "concatenada",
                 qualificacao / f"publicar-m4-j{n}.json", trabalho)
    justapor(modelo_id, b1 / "publicar-m4", 4, final / "publicar-m4-j4", "intercalada",
             qualificacao / "publicar-m4-j4-intercalado.json", trabalho)
    for origem in FORMAS_LOTE:
        nome = origem.rsplit("/", 1)[-1]
        if nome == "publicar-m4":
            continue
        marcar(f"batch: {nome} J2, J3 and J4")
        for n in (2, 3, 4):
            rodar_passo("montar_J4_pesos.py", ["--raiz-gerador", str(GERADOR), "--b1", str(b1 / origem), "--do-b1",
                                               "--vagas", str(n), "--modo", "vagas", "--familias", FAMILIAS_VAGAS,
                                               "--saida", str(final / f"{nome}-j{n}"),
                                               "--laudo", str(qualificacao / f"laudo-{nome}-j{n}-vagas.json")],
                        modelo_id, trabalho / f"{nome}-j{n}.log")
    for n in (2, 3, 4):
        escrever_plano(n, contexto, b1, final)


def conferir_com_molde(molde: dict, raiz: Path, pastas: list[str]) -> tuple[int, list[str], list[str]]:
    """Confere cada arquivo das pastas geradas contra o SHA-256 registrado no molde.

    @param molde Molde do pacote.
    @param raiz Pasta de saída (a que contém `programs\\`).
    @param pastas Pastas relativas geradas (`programs/b1-<N>`, `programs/batch-<N>`).
    @return tuple (arquivos iguais, caminhos diferentes, caminhos sem SHA-256 no molde).
    """
    esperados = {a["caminho"]: a["sha256"] for a in molde["artefatos"]}
    iguais, diferentes, sem_registro = 0, [], []
    for pasta in pastas:
        for arquivo in sorted((raiz / pasta).rglob("*")):
            if not arquivo.is_file():
                continue
            relativo = arquivo.relative_to(raiz).as_posix()
            if relativo not in esperados:
                sem_registro.append(relativo)
            elif sha256(arquivo) == esperados[relativo]:
                iguais += 1
            else:
                diferentes.append(relativo)
    faltando = [c for c in esperados if any(c.startswith(p + "/") for p in pastas) and not (raiz / c).is_file()]
    return iguais, diferentes + [f"{c} (missing)" for c in faltando], sem_registro


def programas(modelo_id: str, contexto: int, lote: bool, saida: Path) -> int:
    """Gera os programas de um contexto do molde e confere com os SHA-256 dele.

    @param modelo_id Id do catálogo.
    @param contexto Tokens por vaga (uma chave de `programas` do molde).
    @param lote True para gerar também `programs\\batch-<N>`.
    @param saida Pasta que recebe `programs\\b1-<N>` e `programs\\batch-<N>` (o leiaute do `napkin package --source`).
    @return int 0 com tudo igual ao molde.
    @throws SystemExit Contexto fora do molde, lote pedido num contexto sem lote, pasta de destino existente, passo
            do gerador com erro ou arquivo com SHA-256 diferente do molde.
    @llmdoc Com `--batch` e o B1 já gerado em `<saída>\\programs\\b1-<N>`, o B1 não é refeito. A pasta de trabalho só é
            apagada com tudo conferido.
    """
    molde = pacote.carregar_molde(modelo_id)
    entrada = molde["programas"].get(str(contexto))
    if entrada is None:
        raise SystemExit(f"{modelo_id} has no programs for context {contexto}; the template has: "
                         f"{', '.join(sorted(molde['programas'], key=int))}")
    if lote and "lote" not in entrada:
        raise SystemExit(f"the template of {modelo_id} lists no batch programs for context {contexto}")
    b1 = saida / "programs" / f"b1-{contexto}"
    batch = saida / "programs" / f"batch-{contexto}"
    gerar_b1 = not (lote and b1.is_dir())
    if gerar_b1 and b1.exists():
        raise SystemExit(f"{b1} already exists: choose a new --output folder")
    if lote and batch.exists():
        raise SystemExit(f"{batch} already exists: choose a new --output folder")
    trabalho = saida / f".programas-{contexto}"
    if trabalho.exists():
        raise SystemExit(f"{trabalho} already exists (a previous run failed): remove it and run again")
    trabalho.mkdir(parents=True)
    pastas = []
    if gerar_b1:
        etapa_b1(modelo_id, contexto, entrada["quente_linhas"], trabalho, b1)
        pastas.append(f"programs/b1-{contexto}")
    else:
        marcar(f"B1 context={contexto}: using {b1}")
    if lote:
        etapa_lote(modelo_id, contexto, b1, trabalho, batch)
        pastas.append(f"programs/batch-{contexto}")
    iguais, diferentes, sem_registro = conferir_com_molde(molde, saida, pastas)
    if diferentes:
        raise SystemExit(f"{len(diferentes)} file(s) differ from the SHA-256 in models\\engines\\{modelo_id}.json "
                         f"(logs in {trabalho}):\n  " + "\n  ".join(diferentes))
    shutil.rmtree(trabalho)
    if sem_registro:
        print(f"{len(sem_registro)} file(s) have no SHA-256 in the template and were not compared")
    print(f"Programs of {modelo_id} for context {contexto} written to {saida / 'programs'}: {iguais} file(s) "
          "identical to the template")
    return 0
