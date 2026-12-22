"""Pacote do motor no GitHub Releases: montar as partes (quem publica) e baixar e instalar (o `napkin pull`).

Responsabilidades:
- montar, a partir da pasta de origem do pacote e do build do modelo, um `.tar` determinístico com todos os artefatos
  do molde e os binários do build (`napkin-engine.dll`/`libnapkin-engine.so`, `napkin-resident.exe`/`napkin-resident`,
  `build-receipt.tsv`), cortado em partes abaixo do limite de 2 GiB por arquivo do GitHub Releases, com o SHA-256 de
  cada parte e um JSON com a lista (`napkin package --release`);
- gravar no molde `models/engines/<id>.json` a seção `release` do sistema em que rodou (`windows` ou `linux`: tag,
  partes, SHA-256 dos binários e, no Linux, os requisitos deles), sem tocar na do outro sistema; ela só deve ir ao
  repositório depois que o release existir;
- no `pull`, escolher o pacote do sistema da máquina e, quando os binários dele não existem ou não servem, instalar o
  resto do pacote e indicar o `napkin build`;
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


def sistema_atual() -> str:
    """Chave deste sistema na seção `release` do molde: `windows` ou `linux`."""
    return "windows" if eh_windows() else "linux"


def releases_por_sistema(molde: dict) -> dict[str, dict]:
    """Lê a seção `release` do molde como `{sistema: seção}`.

    @param molde Molde do modelo.
    @return dict[str, dict] Uma seção `{tag, partes, binarios[, requisitos]}` por sistema publicado; vazio sem release.
    @llmdoc Aceita o formato anterior, uma seção única com `tag` na raiz: o sistema dela sai dos nomes dos binários
            (`.dll`/`.exe` = Windows).
    """
    secao = molde.get("release") or {}
    if "tag" not in secao:
        return dict(secao)
    windows = any(nome.endswith((".dll", ".exe")) for nome in secao["binarios"])
    return {"windows" if windows else "linux": secao}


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


def _info_tar(nome: str, tamanho: int, *, executavel: bool = False) -> tarfile.TarInfo:
    """Cabeçalho determinístico de um arquivo do `.tar`.

    @param nome Caminho dentro do `.tar` (com `/`).
    @param tamanho Bytes.
    @param executavel Quando verdadeiro, grava modo `0755` (ex.: executável `napkin-resident` no POSIX).
    @return tarfile.TarInfo Com mtime 0, dono 0 e modo `0755` ou `0644`.
    """
    info = tarfile.TarInfo(nome)
    info.size, info.mtime, info.mode = tamanho, 0, (0o755 if executavel else 0o644)
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def montar_release(modelo_id: str, origem: Path, pasta_build: Path, saida: Path, tag: str) -> int:
    """Monta as partes do release do pacote do motor de um modelo, para o sistema atual, e grava a seção dele no molde.

    @param modelo_id Id do catálogo.
    @param origem Pasta de origem do pacote (o leiaute que `napkin package --source` consome).
    @param pasta_build Pasta do build do modelo (`kernels\\<id>`), com os binários de BINARIOS_BUILD.
    @param saida Pasta nova onde ficam as partes e o JSON.
    @param tag Tag do release no GitHub.
    @return int 0.
    @throws SystemExit Pasta de saída existente, molde sem artefatos, artefato ausente ou com SHA-256 diferente do
            molde, binário do build ausente ou diferente do `build-receipt.tsv`.
    @llmdoc Confere cada artefato contra o molde antes de pô-lo no `.tar`. O JSON `<prefixo>.json` repete a seção do
            sistema, para conferência de quem publica. Só a seção do sistema atual é trocada: rodar no Windows e no
            Linux deixa as duas, e as partes do Linux levam `-linux` no nome para caberem na mesma tag. No Linux, a
            seção ganha `requisitos`, lidos dos próprios binários.
    """
    molde = pacote.carregar_molde(modelo_id)
    sem_artefatos_nativo = (molde.get("motor_nativo") == "mistral5")
    if not molde["artefatos"] and not sem_artefatos_nativo:
        raise SystemExit(f"the template of {modelo_id} lists no artifacts: record them first with --record")
    faltam = [n for n in BINARIOS_BUILD if not (pasta_build / n).is_file()]
    if faltam:
        raise SystemExit(f"engine build missing in {pasta_build} ({', '.join(faltam)}): run 'napkin build {modelo_id}'")
    if not recibo_confere(pasta_build, nomes_artefatos_build()):
        raise SystemExit(f"build-receipt.tsv in {pasta_build} does not describe these binaries: run 'napkin build "
                         f"{modelo_id}' on this system again")
    if saida.exists():
        raise SystemExit(f"{saida} already exists: choose a new folder")
    requisitos = {}
    if not eh_windows():
        from .requisitos_linux import ler_requisitos
        requisitos = {"requisitos": ler_requisitos([pasta_build / n for n in nomes_artefatos_build()])}
    saida.mkdir(parents=True)
    prefixo = f"napkin-{modelo_id}-engine{'' if eh_windows() else '-linux'}.tar"
    binarios = {n: pacote.sha256_arquivo(pasta_build / n) for n in BINARIOS_BUILD}
    escritor = EscritorPartes(saida, prefixo, TAMANHO_PARTE)
    total = sum(a["bytes"] for a in molde["artefatos"])
    feito = 0
    _, nome_residente = nomes_artefatos_build()
    with tarfile.open(fileobj=escritor, mode="w|", format=tarfile.PAX_FORMAT) as arquivo_tar:
        for nome in BINARIOS_BUILD:
            eh_exec = (not eh_windows()) and (nome == nome_residente)
            with open(pasta_build / nome, "rb") as arq:
                arquivo_tar.addfile(_info_tar(nome, (pasta_build / nome).stat().st_size, executavel=eh_exec), arq)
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
    secao = {"tag": tag, "partes": escritor.partes, "binarios": binarios, **requisitos}
    (saida / f"{prefixo}.json").write_text(json.dumps({"modelo": modelo_id, "sistema": sistema_atual(), **secao},
                                                      indent=2) + "\n", encoding="utf-8")
    molde["release"] = dict(sorted({**releases_por_sistema(molde), sistema_atual(): secao}.items()))
    caminho_molde = pacote.caminho_molde(modelo_id)
    temporario = caminho_molde.with_name(caminho_molde.name + ".tmp")
    temporario.write_text(json.dumps(molde, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, caminho_molde)
    for parte in escritor.partes:
        print(f"  {parte['nome']}  {parte['bytes']:,} bytes  {parte['sha256']}")
    print(f"Release files of {modelo_id} in {saida}; the template now has the {sistema_atual()} 'release' section for "
          f"tag {tag} (commit it only after the release is published)", flush=True)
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


def _campos_recibo(pasta: Path) -> list[list[str]]:
    """Linhas `[chave, valor]` do `build-receipt.tsv` da pasta (vazia sem recibo)."""
    recibo = pasta / "build-receipt.tsv"
    if not recibo.is_file():
        return []
    return [linha.split("\t", 1) for linha in recibo.read_text(encoding="utf-8").splitlines() if "\t" in linha]


def recibo_confere(pasta: Path, nomes: tuple[str, ...]) -> bool:
    """Diz se o `build-receipt.tsv` da pasta descreve exatamente estes binários.

    @param pasta Pasta `kernels\\<id>`.
    @param nomes Binários que o recibo tem de listar com o SHA-256 atual.
    @return bool False sem recibo, com binário fora dele ou com SHA-256 diferente.
    @llmdoc Uma pasta pode ter os binários dos dois sistemas, mas só um recibo: o do último build. Sem esta conferência o
            release de um sistema sairia com o recibo do outro.
    """
    somas = {nome: sha for chave, valor in _campos_recibo(pasta) if chave == "sha256"
             for sha, nome in [valor.split("  ", 1)]}
    return all(nome in somas and pacote.sha256_arquivo(pasta / nome) == somas[nome] for nome in nomes)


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
    campos = _campos_recibo(pasta_pacote)
    if not campos or next((valor for chave, valor in campos if chave == "origem"), None) != origem_build():
        return False
    somas = [valor.split("  ", 1) for chave, valor in campos if chave == "sha256"]
    return bool(somas) and all((pasta_pacote / nome).is_file() and pacote.sha256_arquivo(pasta_pacote / nome) == sha
                               for sha, nome in somas)


def _ordem_instalacao_binarios(binarios: dict[str, str]) -> list[str]:
    """Ordena os nomes dos binários do release para instalação segura (residente primeiro, recibo por último).

    @param binarios Mapa `{nome: sha256}` da seção `release.binarios`.
    @return list[str] Lista ordenada de nomes.
    @llmdoc Trocar o executável do residente antes da DLL e deixar `build-receipt.tsv` por último garante que um
            bloqueio no Windows falhe no primeiro arquivo e que o recibo só seja atualizado com todos os binários já
            no lugar.
    """
    motor, residente = nomes_artefatos_build()
    prioridade = {residente: 0, motor: 1, "build-receipt.tsv": 3}
    return sorted(binarios.keys(), key=lambda nome: (prioridade.get(nome, 2), nome))


def _exigir_binarios_gravaveis_windows(pasta_pacote: Path, nomes: list[str]) -> None:
    """No Windows, verifica se os binários existentes em `pasta_pacote` podem ser substituídos.

    @param pasta_pacote Pasta `kernels\\<id>`.
    @param nomes Nomes dos arquivos a substituir.
    @return None
    @throws SystemExit Se algum arquivo existente estiver travado por outro processo (ex.: residente ou servidor).
    @llmdoc Executada antes do download e antes da substituição para evitar baixar gigabytes ou falhar no meio da
            troca de arquivos quando um processo fora do registro segura o executável ou a DLL.
    """
    if not eh_windows():
        return
    for nome in nomes:
        alvo = pasta_pacote / nome
        if alvo.exists():
            try:
                with open(alvo, "r+b"):
                    pass
            except OSError as erro:
                raise SystemExit(
                    f"cannot replace {alvo} ({erro}); stop any running resident or server using {pasta_pacote} "
                    "and retry"
                ) from None


def _extraido_integro(extraido: Path, molde: dict, release: dict) -> bool:
    """Diz se `extraido` de uma tentativa anterior já contém binários e artefatos com os SHA-256 do molde.

    @param extraido Pasta `dados/downloads/<id>/extraido`.
    @param molde Molde do modelo contendo `artefatos`.
    @param release Seção do sistema cujo pacote seria baixado.
    @return bool True se todos os binários de `release.binarios` e todos os `artefatos` estiverem intactos.
    @llmdoc Permite que uma retentativa de `napkin pull` (por exemplo após parar o residente ou liberar um bloqueio
            de antivírus) reutilize a extração já conferida sem baixar novamente gigabytes do GitHub Releases.
    """
    if not extraido.is_dir():
        return False
    for nome, sha in release["binarios"].items():
        caminho = extraido / nome
        if not caminho.is_file() or pacote.sha256_arquivo(caminho) != sha:
            return False
    for artefato in molde.get("artefatos", []):
        caminho = extraido / artefato["caminho"]
        if not caminho.is_file() or caminho.stat().st_size != artefato["bytes"] \
                or pacote.sha256_arquivo(caminho) != artefato["sha256"]:
            return False
    return True


def _exigir_sem_rollback_incompleto(modelo_id: str, pasta_pacote: Path) -> None:
    """Recusa sobrescrever `pasta_pacote` se existir um backup de troca interrompida ou rollback incompleto.

    @param modelo_id Id do catálogo.
    @param pasta_pacote Pasta pública `kernels\\<id>`.
    @return None
    @throws SystemExit Se `pasta_pacote/.atualizando/anterior` contiver `TROCA_EM_ANDAMENTO` com arquivos de backup.
    @llmdoc O marcador é gravado atomicamente (`.tmp` + `fsync` + `os.replace`) antes do primeiro `os.replace` e
            removido com tolerância a bloqueio transitório logo após a troca ou o rollback completo.
    """
    from .build import troca_incompleta_pendente

    backup = pasta_pacote / ".atualizando" / "anterior"
    if troca_incompleta_pendente(backup):
        raise SystemExit(
            f"a previous engine swap did not complete in {backup}; restore or remove it before updating {modelo_id}"
        )


def _instalar_binarios_release(modelo_id: str, extraido: Path, pasta_pacote: Path, binarios: dict[str, str]) -> None:
    """Substitui os binários do release em `pasta_pacote` de forma transacional no mesmo volume, com rollback.

    @param modelo_id Id do catálogo.
    @param extraido Pasta temporária onde o `.tar` foi extraído (preservada intacta em caso de erro).
    @param pasta_pacote Pasta pública `kernels\\<id>`.
    @param binarios Mapa `{nome: sha256}` da seção `release.binarios` já conferido contra `extraido`.
    @return None
    @throws SystemExit Se um residente vivo usar `pasta_pacote`, houver marcador de troca incompleta anterior ou
            alguma troca falhar (tentando restaurar os arquivos anteriores e relatando falhas de rollback sem
            apagar o backup).
    @llmdoc Copia os novos binários para `pasta_pacote/.atualizando/novos` (com `fsync`, conferência de SHA-256 e
            `chmod 0755` no executável do residente no POSIX), repete a guarda de residente e o teste `r+b`
            imediatamente antes dos `os.replace`, grava `TROCA_EM_ANDAMENTO` atomicamente antes de mover o primeiro
            arquivo e remove o marcador de forma tolerante a bloqueio após a troca ou o rollback completo.
    """
    from .build import (
        NOME_MARCADOR_TROCA,
        exigir_sem_residente_em_uso,
        gravar_marcador_troca,
        limpar_marcador_troca,
    )

    _exigir_sem_rollback_incompleto(modelo_id, pasta_pacote)
    ordem = _ordem_instalacao_binarios(binarios)
    _, nome_residente = nomes_artefatos_build()
    pasta_pacote.mkdir(parents=True, exist_ok=True)

    staging = pasta_pacote / ".atualizando"
    backup = staging / "anterior"
    marcador_troca = backup / NOME_MARCADOR_TROCA
    novos = staging / "novos"
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    if novos.exists():
        shutil.rmtree(novos, ignore_errors=True)
    backup.mkdir(parents=True, exist_ok=True)
    novos.mkdir(parents=True, exist_ok=True)

    for nome in ordem:
        destino_novo = novos / nome
        pacote.copiar_conferindo(extraido / nome, destino_novo, binarios[nome])
        if not eh_windows() and nome == nome_residente:
            os.chmod(destino_novo, 0o755)

    exigir_sem_residente_em_uso(modelo_id, pasta_pacote, acao="update")
    _exigir_binarios_gravaveis_windows(pasta_pacote, ordem)
    gravar_marcador_troca(marcador_troca, modelo_id)

    movidos_backup: list[str] = []
    instalados: list[str] = []
    try:
        for nome in ordem:
            alvo = pasta_pacote / nome
            if alvo.exists():
                os.replace(alvo, backup / nome)
                movidos_backup.append(nome)
        for nome in ordem:
            os.replace(novos / nome, pasta_pacote / nome)
            instalados.append(nome)
    except OSError as erro:
        falhas_rollback: list[str] = []
        for nome in reversed(instalados):
            try:
                os.replace(pasta_pacote / nome, novos / nome)
            except OSError as erro_rb:
                falhas_rollback.append(f"revert {nome}: {erro_rb}")
        for nome in reversed(movidos_backup):
            try:
                os.replace(backup / nome, pasta_pacote / nome)
            except OSError as erro_rb:
                falhas_rollback.append(f"restore {nome}: {erro_rb}")
        if falhas_rollback:
            raise SystemExit(
                f"cannot install engine release binaries into {pasta_pacote} ({erro}); rollback was incomplete "
                f"({'; '.join(falhas_rollback)}); previous files remain backed up in {backup}"
            ) from None
        limpar_marcador_troca(marcador_troca, staging)
        raise SystemExit(
            f"cannot install engine release binaries into {pasta_pacote} ({erro}); previous files were restored; "
            "stop any running resident or server using this folder and retry"
        ) from None
    limpar_marcador_troca(marcador_troca, staging)


def garantir_pacote(modelo_id: str, pasta_pacote: Path, pasta_pesos: Path, pasta_downloads: Path) -> None:
    """Baixa e instala o pacote do motor de um modelo quando ele falta ou está desatualizado em `kernels\\<id>`.

    @param modelo_id Id do catálogo.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_pesos Pasta dos pesos (para a torre de visão).
    @param pasta_downloads Pasta dos temporários (`dados\\downloads\\<id>`).
    @return None
    @throws SystemExit Residente ativo bloqueando substituição, disco insuficiente, falha de download, SHA-256
            diferente ou falha da instalação.
    @llmdoc Pacote já completo (`pacote.conferir_pacote` sem faltas) e com os binários do build iguais aos SHA-256 da
            seção `release` não é baixado; binário diferente faz baixar e trocar o pacote inteiro com guarda de
            residente ativo e rollback transacional no mesmo volume, salvo um build do `napkin build` deste clone
            (`build_local`), que é mantido com aviso (só os artefatos que faltam são instalados). Se `extraido` de
            uma tentativa anterior já estiver íntegro com todos os SHA-256 conferidos, reutiliza-o sem baixar de novo.
            Usa a seção de release deste sistema. Sem ela, ou com binários que não rodam aqui (glibc, libstdc++ ou HIP
            do ROCm, ou falha ao carregar a biblioteca já baixada), instala só os artefatos e indica o `napkin build`.
            Molde sem a seção `release` (pacote ainda não publicado) não é erro do `pull`, que já baixou os pesos:
            imprime como montar o pacote localmente e volta. O disco exigido é o das partes mais o do pacote
            instalado, com folga de 10%: as partes lidas são apagadas durante a extração, e o extraído é apagado
            depois da instalação concluída.
    """
    from .build import exigir_sem_residente_em_uso

    molde = pacote.carregar_molde(modelo_id)
    faltas = pacote.conferir_pacote(molde, pasta_pacote, pasta_pesos=pasta_pesos)
    releases = releases_por_sistema(molde)
    if not releases:
        if not faltas:
            print(f"Engine package of {modelo_id} already installed in {pasta_pacote}")
            return
        print(f"The engine package of {modelo_id} is not published yet: build it with 'napkin build {modelo_id}' "
              f"and install it with 'napkin package {modelo_id} --source <folder>'", flush=True)
        return
    release = releases.get(sistema_atual())
    recusa = _recusa_binarios(release)
    if recusa:
        _instalar_sem_binarios(modelo_id, molde, release or next(iter(releases.values())), recusa, faltas,
                               pasta_pacote, pasta_pesos, pasta_downloads)
        return
    diferentes = [n for n, sha in release["binarios"].items()
                  if not (pasta_pacote / n).is_file() or pacote.sha256_arquivo(pasta_pacote / n) != sha]
    manter_build = bool(diferentes) and build_local(pasta_pacote)
    if manter_build:
        print(
            f"Keeping your own engine build in {pasta_pacote} (napkin build); release {release['tag']} "
            f"binaries are not installed (run 'napkin build {modelo_id}' to rebuild)",
            flush=True,
        )
        diferentes = []
    if not faltas and not diferentes:
        print(f"Engine package of {modelo_id} already installed in {pasta_pacote}")
        return
    if diferentes and not faltas:
        print(f"The engine build in {pasta_pacote} is not the one of release {release['tag']} "
              f"({', '.join(diferentes)}): replacing it", flush=True)
    if diferentes:
        _exigir_sem_rollback_incompleto(modelo_id, pasta_pacote)
        exigir_sem_residente_em_uso(modelo_id, pasta_pacote, acao="update")
        _exigir_binarios_gravaveis_windows(pasta_pacote, _ordem_instalacao_binarios(release["binarios"]))
    extraido = _baixar_e_extrair(modelo_id, molde, release, pasta_downloads)
    if diferentes:
        if not eh_windows():
            from .requisitos_linux import erro_de_carga, pasta_hip
            erro = erro_de_carga(extraido / nomes_artefatos_build()[0]) if pasta_hip() is not None else None
            if erro:
                _instalar_sem_binarios(modelo_id, molde, release, f"they do not load on this system ({erro})", faltas,
                                       pasta_pacote, pasta_pesos, pasta_downloads)
                return
        _instalar_binarios_release(modelo_id, extraido, pasta_pacote, release["binarios"])
    pacote.instalar_pacote(modelo_id, extraido, pasta_pacote, pasta_pesos)
    shutil.rmtree(extraido)


def _recusa_binarios(release: dict | None) -> str | None:
    """Diz por que os binários publicados não servem nesta máquina, antes de baixar.

    @param release Seção do sistema atual, ou None quando o sistema não foi publicado.
    @return str | None Motivo em inglês, ou None quando servem.
    """
    if release is None or not set(nomes_artefatos_build()).issubset(release["binarios"]):
        return f"this release has no {sistema_atual().capitalize()} binaries"
    if eh_windows():
        return None
    from .requisitos_linux import impedimentos
    return "; ".join(impedimentos(release.get("requisitos", {}))) or None


def _instalar_sem_binarios(modelo_id: str, molde: dict, fonte: dict, recusa: str, faltas: list[str],
                           pasta_pacote: Path, pasta_pesos: Path, pasta_downloads: Path) -> None:
    """Instala só os arquivos do pacote que não dependem do sistema e indica o `napkin build` para os binários.

    @param modelo_id Id do catálogo.
    @param molde Molde do modelo.
    @param fonte Seção de release de onde tirar os artefatos (a de outro sistema serve: eles são os mesmos).
    @param recusa Por que os binários publicados não são usados.
    @param faltas Retorno de `pacote.conferir_pacote`.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_pesos Pasta dos pesos.
    @param pasta_downloads Pasta dos temporários.
    @return None
    @llmdoc Nada é baixado quando só falta a biblioteca do motor ou o modelo não tem artefatos. Um build deste clone é
            mantido sem aviso, porque a alternativa indicada já foi feita.
    """
    if any(f != nomes_artefatos_build()[0] for f in faltas):
        if molde["artefatos"]:
            extraido = _baixar_e_extrair(modelo_id, molde, fonte, pasta_downloads)
            pacote.instalar_pacote(modelo_id, extraido, pasta_pacote, pasta_pesos)
        else:
            pacote.instalar_pacote(modelo_id, pasta_pacote, pasta_pacote, pasta_pesos)
    shutil.rmtree(pasta_downloads / "extraido", ignore_errors=True)
    if build_local(pasta_pacote):
        print(f"Engine package of {modelo_id} ready in {pasta_pacote}, with your own engine build")
        return
    print(f"The prebuilt engine binaries of {modelo_id} were not installed: {recusa}.\n"
          f"Build them on this machine with 'napkin build {modelo_id}'", flush=True)


def _baixar_e_extrair(modelo_id: str, molde: dict, release: dict, pasta_downloads: Path) -> Path:
    """Baixa as partes de uma seção de release, extrai e confere os binários.

    @param modelo_id Id do catálogo.
    @param molde Molde do modelo (para conferir os artefatos de uma extração anterior).
    @param release Seção `{tag, partes, binarios}` a baixar.
    @param pasta_downloads Pasta dos temporários (`dados\\downloads\\<id>`).
    @return Path Pasta `extraido`, conferida.
    @throws SystemExit Disco insuficiente, falha de download ou SHA-256 diferente.
    """
    extraido = pasta_downloads / "extraido"
    if _extraido_integro(extraido, molde, release):
        print(f"Reusing previously extracted engine package of {modelo_id} in {extraido}", flush=True)
    else:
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
        if extraido.exists():
            shutil.rmtree(extraido)
        print("Extracting ...", flush=True)
        with io.BufferedReader(LeitorPartes(caminhos), PEDACO) as leitor:
            with tarfile.open(fileobj=leitor, mode="r|") as arquivo_tar:
                arquivo_tar.extractall(extraido, filter="data")
        for caminho in caminhos:
            caminho.unlink(missing_ok=True)
        for nome, sha in release["binarios"].items():
            caminho_bin = extraido / nome
            if not caminho_bin.is_file() or pacote.sha256_arquivo(caminho_bin) != sha:
                raise SystemExit(f"{nome} of the engine package does not match its SHA-256: run 'napkin pull' again")
    return extraido
