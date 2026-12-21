"""Pacote do motor no GitHub Releases: montar as partes (quem publica) e baixar e instalar (o `napkin pull`).

Responsabilidades:
- montar, a partir da pasta de origem do pacote e do build do modelo, um `.tar` determinístico com todos os artefatos
  do molde e os binários do build (`napkin-engine.dll`/`libnapkin-engine.so`, `napkin-resident.exe`/`napkin-resident`,
  `build-receipt.tsv`), cortado em partes abaixo do limite de 2 GiB por arquivo do GitHub Releases, com o SHA-256 de
  cada parte e um JSON com a lista (`napkin package --release`);
- gravar no molde `models/engines/<id>.json` a seção `release` (tag, partes e SHA-256 dos binários), que só deve ir
  ao repositório depois que o release existir;
- no `pull`, quando o pacote do modelo falta em `kernels\\<id>`, baixar as partes do release com retomada, conferir o
  SHA-256 de cada uma, extrair o `.tar` de forma segura, instalar os binários conferidos e o pacote
  (`pacote.instalar_pacote`) e apagar os temporários.

@package napkin.release
@llmdoc O `.tar` é determinístico (ordem alfabética, mtime 0, dono 0 e sem nomes de usuário): o mesmo conteúdo gera as
        mesmas partes. As partes são cortadas no meio do fluxo do `.tar` (não são arquivos `.tar` válidos sozinhas); a
        extração lê as partes em sequência por `LeitorPartes`, apagando cada parte já lida, e usa o filtro `data` do
        `tarfile` (recusa caminho absoluto, `..` e links). Os binários do build vão na raiz do `.tar` e os artefatos
        nos caminhos do molde. Sem a seção `release` no molde, o `pull` diz que o pacote ainda não foi publicado e como
        montá-lo localmente (`napkin build` e `napkin package --source`). URL das partes:
        `https://github.com/mavizao/napkin/releases/download/<tag>/<parte>`.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import pacote
from .plataforma import eh_windows, nomes_artefatos_build

URL_RELEASES = "https://github.com/mavizao/napkin/releases/download"
TAMANHO_PARTE = 1_900_000_000
BINARIOS_BUILD = (*nomes_artefatos_build(), "build-receipt.tsv")
PEDACO = 8 << 20


class EscritorPartes(io.RawIOBase):
    """Arquivo de escrita que corta o fluxo em partes de tamanho fixo e calcula o SHA-256 de cada uma.

    @llmdoc Usado como `fileobj` do `tarfile` em modo `w|`. `partes` acumula `{nome, bytes, sha256}` na ordem.
    """

    def __init__(self, pasta: Path, prefixo: str, tamanho: int) -> None:
        """Prepara a escrita.

        @param pasta Pasta de saída (nova).
        @param prefixo Nome base das partes (`<prefixo>.001`, `.002`, ...).
        @param tamanho Bytes por parte.
        @return None
        """
        super().__init__()
        self.pasta, self.prefixo, self.tamanho = pasta, prefixo, tamanho
        self.partes: list[dict] = []
        self._arquivo = None
        self._soma = None
        self._escritos = 0

    def writable(self) -> bool:
        """Contrato de `io.RawIOBase`.

        @return bool Sempre verdadeiro.
        """
        return True

    def _abrir(self) -> None:
        """Abre a próxima parte.

        @return None
        """
        nome = f"{self.prefixo}.{len(self.partes) + 1:03d}"
        self._arquivo = open(self.pasta / nome, "xb")
        self._soma = hashlib.sha256()
        self._escritos = 0
        self.partes.append({"nome": nome, "bytes": 0, "sha256": ""})

    def _fechar_parte(self) -> None:
        """Fecha a parte aberta e registra tamanho e SHA-256.

        @return None
        """
        if self._arquivo is None:
            return
        self._arquivo.close()
        self.partes[-1]["bytes"] = self._escritos
        self.partes[-1]["sha256"] = self._soma.hexdigest()
        self._arquivo = None

    def write(self, dados) -> int:
        """Escreve bytes, abrindo partes novas quando a atual enche.

        @param dados Bytes a escrever.
        @return int Quantidade escrita.
        """
        vista = memoryview(dados)
        total = len(vista)
        while len(vista):
            if self._arquivo is None:
                self._abrir()
            cabe = self.tamanho - self._escritos
            pedaco = vista[:cabe]
            self._arquivo.write(pedaco)
            self._soma.update(pedaco)
            self._escritos += len(pedaco)
            vista = vista[len(pedaco):]
            if self._escritos == self.tamanho:
                self._fechar_parte()
        return total

    def close(self) -> None:
        """Fecha a última parte.

        @return None
        """
        self._fechar_parte()
        super().close()


class LeitorPartes(io.RawIOBase):
    """Arquivo de leitura que encadeia as partes baixadas, apagando cada uma depois de lida.

    @llmdoc Usado como `fileobj` do `tarfile` em modo `r|`, para a extração não precisar de espaço para o `.tar`
            inteiro e o extraído ao mesmo tempo.
    """

    def __init__(self, caminhos: list[Path]) -> None:
        """Prepara a leitura.

        @param caminhos Partes na ordem.
        @return None
        """
        super().__init__()
        self._pendentes = list(caminhos)
        self._arquivo = None
        self._atual: Path | None = None

    def readable(self) -> bool:
        """Contrato de `io.RawIOBase`.

        @return bool Sempre verdadeiro.
        """
        return True

    def readinto(self, destino) -> int:
        """Lê da parte atual e passa para a próxima no fim dela.

        @param destino Buffer a preencher.
        @return int Bytes lidos (0 no fim da última parte).
        """
        while True:
            if self._arquivo is None:
                if not self._pendentes:
                    return 0
                self._atual = self._pendentes.pop(0)
                self._arquivo = open(self._atual, "rb")
            lidos = self._arquivo.readinto(destino)
            if lidos:
                return lidos
            self._arquivo.close()
            self._arquivo = None
            self._atual.unlink()

    def close(self) -> None:
        """Fecha a parte aberta (o `tarfile` para no fim do arquivo, antes do EOF da última parte).

        @return None
        """
        if self._arquivo is not None:
            self._arquivo.close()
            self._arquivo = None
        super().close()


def _info_tar(nome: str, tamanho: int) -> tarfile.TarInfo:
    """Cabeçalho determinístico de um arquivo do `.tar`.

    @param nome Caminho dentro do `.tar` (com `/`).
    @param tamanho Bytes.
    @return tarfile.TarInfo Com mtime 0, dono 0 e modo 0644.
    """
    info = tarfile.TarInfo(nome)
    info.size, info.mtime, info.mode = tamanho, 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def montar_release(modelo_id: str, origem: Path, pasta_build: Path, saida: Path, tag: str) -> int:
    """Monta as partes do release do pacote do motor de um modelo e grava a seção `release` no molde.

    @param modelo_id Id do catálogo.
    @param origem Pasta de origem do pacote (o leiaute que `napkin package --source` consome).
    @param pasta_build Pasta do build do modelo (`kernels\\<id>`), com os binários de BINARIOS_BUILD.
    @param saida Pasta nova onde ficam as partes e o JSON.
    @param tag Tag do release no GitHub.
    @return int 0.
    @throws SystemExit Pasta de saída existente, molde sem artefatos, artefato ausente ou com SHA-256 diferente do
            molde, ou binário do build ausente.
    @llmdoc Confere cada artefato contra o molde antes de pô-lo no `.tar`. O JSON `<prefixo>.json` repete a seção
            `release` do molde, para conferência de quem publica.
    """
    molde = pacote.carregar_molde(modelo_id)
    sem_artefatos_nativo = (molde.get("motor_nativo") == "mistral5")
    if not molde["artefatos"] and not sem_artefatos_nativo:
        raise SystemExit(f"the template of {modelo_id} lists no artifacts: record them first with --record")
    faltam = [n for n in BINARIOS_BUILD if not (pasta_build / n).is_file()]
    if faltam:
        raise SystemExit(f"engine build missing in {pasta_build} ({', '.join(faltam)}): run 'napkin build {modelo_id}'")
    if saida.exists():
        raise SystemExit(f"{saida} already exists: choose a new folder")
    saida.mkdir(parents=True)
    prefixo = f"napkin-{modelo_id}-engine.tar"
    binarios = {n: pacote.sha256_arquivo(pasta_build / n) for n in BINARIOS_BUILD}
    escritor = EscritorPartes(saida, prefixo, TAMANHO_PARTE)
    total = sum(a["bytes"] for a in molde["artefatos"])
    feito = 0
    with tarfile.open(fileobj=escritor, mode="w|", format=tarfile.PAX_FORMAT) as arquivo_tar:
        for nome in BINARIOS_BUILD:
            with open(pasta_build / nome, "rb") as arq:
                arquivo_tar.addfile(_info_tar(nome, (pasta_build / nome).stat().st_size), arq)
        for artefato in sorted(molde["artefatos"], key=lambda a: a["caminho"]):
            caminho = origem / artefato["caminho"]
            if not caminho.is_file() or pacote.sha256_arquivo(caminho) != artefato["sha256"]:
                raise SystemExit(f"{caminho} is missing or does not match the template SHA-256")
            with open(caminho, "rb") as arq:
                arquivo_tar.addfile(_info_tar(artefato["caminho"], artefato["bytes"]), arq)
            feito += artefato["bytes"]
            print(f"\r  {feito / 1e9:6.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    escritor.close()
    print(flush=True)
    secao = {"tag": tag, "partes": escritor.partes, "binarios": binarios}
    (saida / f"{prefixo}.json").write_text(json.dumps({"modelo": modelo_id, **secao}, indent=2) + "\n",
                                           encoding="utf-8")
    molde["release"] = secao
    caminho_molde = pacote.caminho_molde(modelo_id)
    temporario = caminho_molde.with_name(caminho_molde.name + ".tmp")
    temporario.write_text(json.dumps(molde, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, caminho_molde)
    for parte in escritor.partes:
        print(f"  {parte['nome']}  {parte['bytes']:,} bytes  {parte['sha256']}")
    print(f"Release files of {modelo_id} in {saida}; the template now has the 'release' section for tag {tag} "
          "(commit it only after the release is published)", flush=True)
    return 0


def baixar_parte(url: str, destino: Path, esperado: dict) -> None:
    """Baixa uma parte com retomada e confere tamanho e SHA-256.

    @param url URL da parte.
    @param destino Arquivo final.
    @param esperado `{nome, bytes, sha256}` do molde.
    @return None
    @throws SystemExit Falha HTTP, tamanho final diferente ou SHA-256 diferente (o arquivo parcial é apagado).
    @llmdoc Parte já completa e conferida não é baixada de novo. O parcial (`<destino>.parcial`) continua pelo
            cabeçalho `Range`; servidor que ignora o `Range` (200 em vez de 206) recomeça do zero.
    """
    if destino.is_file() and destino.stat().st_size == esperado["bytes"] \
            and pacote.sha256_arquivo(destino) == esperado["sha256"]:
        return
    parcial = destino.with_name(destino.name + ".parcial")
    ja = parcial.stat().st_size if parcial.is_file() else 0
    pedido = urllib.request.Request(url, headers={"User-Agent": "napkin", **({"Range": f"bytes={ja}-"} if ja else {})})
    try:
        resposta = urllib.request.urlopen(pedido, timeout=60)
    except urllib.error.HTTPError as erro:
        raise SystemExit(f"download of {url} failed: HTTP {erro.code}") from None
    except urllib.error.URLError as erro:
        raise SystemExit(f"download of {url} failed: {erro.reason}") from None
    with resposta:
        modo = "ab" if ja and resposta.status == 206 else "wb"
        feito = ja if modo == "ab" else 0
        inicio, ultimo = time.monotonic(), 0.0
        with open(parcial, modo) as arq:
            while bloco := resposta.read(PEDACO):
                arq.write(bloco)
                feito += len(bloco)
                agora = time.monotonic()
                if agora - ultimo > 0.5:
                    taxa = (feito - (ja if modo == "ab" else 0)) / max(agora - inicio, 1e-6) / 1e6
                    print(f"\r  {esperado['nome']}: {feito / 1e9:5.2f} / {esperado['bytes'] / 1e9:.2f} GB "
                          f"({taxa:5.1f} MB/s)", end="", flush=True)
                    ultimo = agora
    print(flush=True)
    if parcial.stat().st_size != esperado["bytes"] or pacote.sha256_arquivo(parcial) != esperado["sha256"]:
        parcial.unlink()
        raise SystemExit(f"{esperado['nome']} does not match its SHA-256: run 'napkin pull' again")
    os.replace(parcial, destino)


def build_local(pasta_pacote: Path) -> bool:
    """Diz se `kernels\\<id>` tem um build feito pelo `napkin build` deste clone, intacto.

    @param pasta_pacote Pasta `kernels\\<id>`.
    @return bool True com `build-receipt.tsv` cuja `origem` é a deste clone (`build.origem_build`: máquina, pasta do
            clone e ambiente Python) e cujos SHA-256 batem com os binários da pasta.
    @llmdoc O recibo do release foi gravado em outra máquina ou em outra pasta, então a origem dele é outra; recibo
            sem `origem` (gravado antes dela existir) não conta como build local. Binário diferente do recibo (build
            interrompido ou arquivo trocado à mão) também não.
    """
    from .build import origem_build
    recibo = pasta_pacote / "build-receipt.tsv"
    if not recibo.is_file():
        return False
    campos = [linha.split("\t", 1) for linha in recibo.read_text(encoding="utf-8").splitlines() if "\t" in linha]
    if next((valor for chave, valor in campos if chave == "origem"), None) != origem_build():
        return False
    somas = [valor.split("  ", 1) for chave, valor in campos if chave == "sha256"]
    return bool(somas) and all((pasta_pacote / nome).is_file() and pacote.sha256_arquivo(pasta_pacote / nome) == sha
                               for sha, nome in somas)


def garantir_pacote(modelo_id: str, pasta_pacote: Path, pasta_pesos: Path, pasta_downloads: Path) -> None:
    """Baixa e instala o pacote do motor de um modelo quando ele falta em `kernels\\<id>`.

    @param modelo_id Id do catálogo.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_pesos Pasta dos pesos (para a torre de visão).
    @param pasta_downloads Pasta dos temporários (`dados\\downloads\\<id>`).
    @return None
    @throws SystemExit Disco insuficiente, falha de download, SHA-256 diferente ou falha da instalação.
    @llmdoc Pacote já completo (`pacote.conferir_pacote` sem faltas) e com os binários do build iguais aos SHA-256 da
            seção `release` não é baixado; binário diferente faz baixar e trocar o pacote inteiro, salvo um build do
            `napkin build` deste clone (`build_local`), que é mantido com aviso (só os artefatos que faltam são
            instalados). Os binários não podem estar em uso: o residente precisa estar parado. Molde sem a seção `release`
            (pacote ainda não publicado) não é erro do `pull`, que já baixou os pesos: imprime como montar o pacote
            localmente e volta. O disco exigido é o das partes
            mais o do pacote instalado, com folga de 10%: as partes lidas são apagadas durante a extração, e o
            extraído é apagado depois da instalação.
    """
    molde = pacote.carregar_molde(modelo_id)
    release = molde.get("release")
    faltas = pacote.conferir_pacote(molde, pasta_pacote)
    binarios_release = (release or {}).get("binarios", {})
    esperados_so = set(nomes_artefatos_build())
    release_compativel_so = bool(release) and esperados_so.issubset(binarios_release.keys())
    diferentes = ([n for n, sha in binarios_release.items()
                   if not (pasta_pacote / n).is_file() or pacote.sha256_arquivo(pasta_pacote / n) != sha]
                  if release_compativel_so else [])
    manter_build = bool(diferentes) and build_local(pasta_pacote)
    if manter_build:
        print(f"Keeping your own engine build in {pasta_pacote} (napkin build); the release binaries are not "
              "installed", flush=True)
        diferentes = []
    if not faltas and not diferentes:
        print(f"Engine package of {modelo_id} already installed in {pasta_pacote}")
        return
    if diferentes and not faltas:
        print(f"The engine build in {pasta_pacote} is not the one of release {release['tag']} "
              f"({', '.join(diferentes)}): replacing it", flush=True)
    if not release:
        print(f"The engine package of {modelo_id} is not published yet: build it with 'napkin build {modelo_id}' "
              f"and install it with 'napkin package {modelo_id} --source <folder>'", flush=True)
        return
    if not release_compativel_so:
        if not build_local(pasta_pacote):
            so_atual = "Windows" if eh_windows() else "Linux/POSIX"
            print(f"The published engine release {release['tag']} of {modelo_id} does not include binaries for "
                  f"{so_atual} (expected {', '.join(sorted(esperados_so))}): build locally with "
                  f"'napkin build {modelo_id}' and install the package with 'napkin package {modelo_id} "
                  "--source <folder>'", flush=True)
            return
        manter_build = True
    total = sum(p["bytes"] for p in release["partes"])
    pasta_downloads.mkdir(parents=True, exist_ok=True)
    livre = shutil.disk_usage(pasta_downloads).free
    if livre < total * 2.2:
        raise SystemExit(f"the engine package of {modelo_id} needs about {total * 2.2 / 1e9:.1f} GB free disk on "
                         f"{pasta_downloads}, found {livre / 1e9:.1f} GB")
    print(f"Downloading the engine package of {modelo_id} ({total / 1e9:.2f} GB, release {release['tag']})")
    caminhos = []
    for parte in release["partes"]:
        destino = pasta_downloads / parte["nome"]
        baixar_parte(f"{URL_RELEASES}/{release['tag']}/{parte['nome']}", destino, parte)
        caminhos.append(destino)
    extraido = pasta_downloads / "extraido"
    if extraido.exists():
        shutil.rmtree(extraido)
    print("Extracting ...", flush=True)
    with io.BufferedReader(LeitorPartes(caminhos), PEDACO) as leitor:
        with tarfile.open(fileobj=leitor, mode="r|") as arquivo_tar:
            arquivo_tar.extractall(extraido, filter="data")
    for caminho in caminhos:
        caminho.unlink(missing_ok=True)
    pasta_pacote.mkdir(parents=True, exist_ok=True)
    for nome, sha in release["binarios"].items():
        if pacote.sha256_arquivo(extraido / nome) != sha:
            raise SystemExit(f"{nome} of the engine package does not match its SHA-256: run 'napkin pull' again")
        if not manter_build:
            os.replace(extraido / nome, pasta_pacote / nome)
    pacote.instalar_pacote(modelo_id, extraido, pasta_pacote, pasta_pesos)
    shutil.rmtree(extraido)
