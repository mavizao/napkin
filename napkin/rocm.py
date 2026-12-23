"""ROCm SDK do NAPKIN: qual versão usar, onde ela fica e como instalá-la uma vez só por máquina.

Responsabilidades:
- guardar num lugar só a versão padrão do ROCm (Windows e Linux) e o índice da AMD de onde ela vem;
- instalar as wheels numa pasta compartilhada por versão, fora do clone, sem o pacote devel (que só o `napkin build` do
  Windows pede), para que um clone novo ou um `.venv` refeito não baixe tudo de novo;
- achar o ROCm para rodar o motor e para compilar: `$ROCM_PATH`, depois o da série padrão entre `/opt/rocm` (Linux),
  ambiente Python atual e pasta compartilhada, e só então um de outra série;
- no Windows, escolher o ROCm que tem a `hiprtcNNNN.dll` com que o motor instalado foi compilado, e instalar essa versão
  quando ela falta (`napkin pull`).

@package napkin.rocm
@llmdoc Usa só a biblioteca padrão e não importa a CLI, para rodar nos instaladores (`python -m napkin.rocm install`) e no
        `doctor` antes da instalação. Subir a versão do ROCm é trocar VERSAO. A pasta compartilhada é um ambiente
        virtual sem pip: o pip do ambiente atual instala nela com `--python`. Textos para a pessoa em inglês;
        identificadores em português.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .plataforma import eh_windows

VERSAO = "10.3.0rc1"
"""Versão das wheels do ROCm instaladas por padrão nos dois sistemas: a mais nova da AMD que não é build diário."""

SERIE = ".".join(VERSAO.split(".")[:2])
"""Série (`10.3`) com que o motor é compilado; outra série funciona com aviso."""

VARIAVEL_ROCM = "ROCM_PATH"
"""Variável de ambiente com a raiz de um ROCm escolhido pela pessoa, nos dois sistemas."""

PACOTE_SITE = "_rocm_sdk_core"
"""Pasta da wheel com o runtime (HIP, hiprtc) e o compilador, dentro do `site-packages`."""

PACOTE_DEVEL = "_rocm_sdk_devel"
"""Pasta em que o pacote devel é aberto, dentro do `site-packages`, na primeira vez que alguém pede a raiz do SDK."""


@dataclass(frozen=True)
class Instalacao:
    """Um ROCm achado nesta máquina.

    @llmdoc `raiz` é a pasta com `bin`, `lib` e `include`; `versao` pode ser vazia (instalação sem o dado); `python` é o
            interpretador que abre o devel das wheels, ou None fora delas (`$ROCM_PATH`, `/opt/rocm`).
    """

    raiz: Path
    versao: str
    python: Path | None

    def descricao(self) -> str:
        """Texto em inglês com versão e pasta, para as mensagens."""
        return f"ROCm {self.versao or '(unknown version)'} in {self.raiz}"

    def da_serie_padrao(self) -> bool:
        """Verdadeiro quando a versão é da série com que o NAPKIN é testado (SERIE)."""
        return self.versao == SERIE or self.versao.startswith(SERIE + ".")


def indice(versao: str) -> str:
    """Índice de wheels da AMD que publica a versão.

    @param versao Versão das wheels (`10.2.0`, `10.3.0rc1`, `10.4.0a20261222`).
    @return str URL do índice estável, de candidatas (`rc`) ou de builds diários (`a`).
    """
    canal = "rc" if "rc" in versao else "nightly" if "a" in versao else "stable"
    return f"https://{canal}.repo.amd.com/rocm/whl-next/"


def _base_compartilhada() -> Path:
    """Pasta do usuário que guarda uma pasta `rocm-<versão>` por versão."""
    if eh_windows():
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "NAPKIN"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "napkin"


def pasta_compartilhada(versao: str = VERSAO) -> Path:
    """Pasta da instalação compartilhada de uma versão, usada por todos os clones do usuário.

    @param versao Versão das wheels.
    @return Path `%LOCALAPPDATA%\\NAPKIN\\rocm-<versão>` ou `~/.local/share/napkin/rocm-<versão>` (com
            `$XDG_DATA_HOME` no lugar de `~/.local/share`, se definida).
    """
    return _base_compartilhada() / f"rocm-{versao}"


def _python_de(ambiente: Path) -> Path:
    """Interpretador de um ambiente virtual."""
    return ambiente / ("Scripts/python.exe" if eh_windows() else "bin/python")


def versao_de(raiz: Path) -> str:
    """Versão do ROCm de uma raiz.

    @param raiz Raiz do ROCm (`/opt/rocm`, `_rocm_sdk_core`, `_rocm_sdk_devel`, ...).
    @return str Versão da wheel instalada ao lado (`10.3.0rc1`) ou a de `.info/version` (`10.3.0`); vazia sem nenhuma.
    """
    if raiz.name.startswith("_rocm_sdk_"):
        for pasta in raiz.parent.glob("rocm_sdk_core-*.dist-info"):
            return pasta.name.removeprefix("rocm_sdk_core-").removesuffix(".dist-info")
    # O `/opt/rocm` só tem atalhos; o `.info` fica na pasta da versão, para onde aponta o `lib`.
    for pasta in (raiz, (raiz / "lib").resolve().parent):
        arquivo = pasta / ".info" / "version"
        if arquivo.is_file():
            return arquivo.read_text(encoding="utf-8", errors="replace").strip().split("-")[0]
    return ""


def _do_site(site: Path, python: Path) -> Instalacao | None:
    """Instalação por wheel num `site-packages`, ou None se ela falta ou ficou pela metade.

    @llmdoc O pip grava o RECORD por último: sem ele, a instalação foi interrompida.
    """
    raiz = site / PACOTE_SITE
    if not raiz.is_dir() or not any(site.glob("rocm_sdk_core-*.dist-info/RECORD")):
        return None
    return Instalacao(raiz, versao_de(raiz), python)


def compartilhadas() -> list[Instalacao]:
    """Instalações compartilhadas completas, a da versão padrão primeiro e as demais da mais nova para a mais antiga."""
    def ordem(pasta: Path) -> tuple:
        """Chave de ordenação: versão padrão no topo, depois os números da versão."""
        return pasta == pasta_compartilhada(), [int(n) for n in re.findall(r"\d+", pasta.name)]

    saida = []
    for pasta in sorted(_base_compartilhada().glob("rocm-*"), key=ordem, reverse=True):
        sites = [pasta / "Lib" / "site-packages"] if eh_windows() else sorted(pasta.glob("lib/python3*/site-packages"))
        saida += [i for s in sites if (i := _do_site(s, _python_de(pasta))) is not None]
    return saida


def do_ambiente() -> Instalacao | None:
    """ROCm instalado por wheel no ambiente Python atual (o `.venv` de instalações antigas), ou None."""
    espec = importlib.util.find_spec(PACOTE_SITE)
    if espec is None or not espec.submodule_search_locations:
        return None
    return _do_site(Path(list(espec.submodule_search_locations)[0]).parent, Path(sys.executable))


@functools.lru_cache(maxsize=None)
def _avisar(mensagem: str) -> None:
    """Imprime um aviso em inglês no stderr, uma vez só por processo."""
    print(f"Warning: {mensagem}", file=sys.stderr, flush=True)


def instalacoes() -> list[Instalacao]:
    """Todos os ROCm que o NAPKIN pode usar, na ordem de preferência.

    @return list[Instalacao] `$ROCM_PATH` e, depois, `/opt/rocm` (Linux), ambiente Python atual e pastas compartilhadas,
            com os da série padrão antes dos outros; só os que existem.
    @llmdoc A série vem antes da pasta para que instalar o ROCm novo tenha efeito em quem já tem um antigo no `.venv` ou no
            `/opt/rocm`. Este é resolvido para a pasta da versão, que não muda quando o sistema troca de ROCm.
            `$ROCM_PATH` que não serve é ignorada com aviso.
    """
    lib = "bin" if eh_windows() else "lib"
    escolhidas = []
    if escolhida := os.environ.get(VARIAVEL_ROCM, "").strip().strip('"'):
        raiz = Path(escolhida)
        if (raiz / lib).is_dir():
            escolhidas.append(Instalacao(raiz, versao_de(raiz), None))
        else:
            _avisar(f"ignoring {VARIAVEL_ROCM}={escolhida}: {raiz / lib} not found")
    demais = []
    if not eh_windows() and Path("/opt/rocm/lib").is_dir():
        raiz = Path("/opt/rocm/lib").resolve().parent
        demais.append(Instalacao(raiz, versao_de(raiz), None))
    if (atual := do_ambiente()) is not None:
        demais.append(atual)
    demais += compartilhadas()
    return escolhidas + sorted(demais, key=lambda i: not i.da_serie_padrao())


def hiprtc_do_motor(residente: Path) -> str | None:
    """Nome da DLL do hiprtc que um motor do Windows carrega.

    @param residente `napkin-resident.exe`, que guarda o nome em UTF-16 para o `LoadLibraryW`.
    @return str | None `hiprtc0717.dll` (ROCm 10.2), `hiprtc0718.dll`...; None sem o arquivo ou sem o nome nele.
    @llmdoc O nome muda a cada série do ROCm, por isso um motor só roda com a série com que foi compilado.
    """
    if not residente.is_file():
        return None
    achado = re.search(rb"h\0i\0p\0r\0t\0c\0((?:[0-9]\0){4})\.\0d\0l\0l\0", residente.read_bytes())
    return f"hiprtc{achado.group(1).decode('utf-16-le')}.dll" if achado else None


def para_rodar_windows(residente: Path | None = None) -> Instalacao | None:
    """ROCm com que um motor do Windows roda.

    @param residente `napkin-resident.exe` do motor, ou None para qualquer ROCm.
    @return Instalacao | None O primeiro de `instalacoes()` com a `hiprtc` que o motor pede; sem motor (ou sem o nome
            nele), o primeiro que houver.
    """
    todas = instalacoes()
    dll = hiprtc_do_motor(residente) if residente is not None else None
    if dll is not None:
        return next((i for i in todas if (i.raiz / "bin" / dll).is_file()), None)
    return todas[0] if todas else None


def versao_do_motor(pasta_motor: Path) -> str:
    """Versão do ROCm com que o motor de uma pasta foi compilado.

    @param pasta_motor Pasta `kernels/<id>`.
    @return str Valor de `rocm_sdk` no `build-receipt.tsv`, ou vazio sem recibo.
    """
    recibo = pasta_motor / "build-receipt.tsv"
    linhas = recibo.read_text(encoding="utf-8").splitlines() if recibo.is_file() else []
    return next((linha.split("\t", 1)[1].strip() for linha in linhas if linha.startswith("rocm_sdk\t")), "")


def _versao_instalavel(pasta_motor: Path) -> str:
    """Versão de wheel que serve ao motor de uma pasta, ou vazio se o recibo não diz uma.

    @llmdoc Um build com `$ROCM_PATH` fora das wheels grava no recibo a versão do `.info` (`10.3.0`, que na AMD pode só
            existir como candidata) ou o caminho do ROCm: na série padrão vale VERSAO; caminho não é versão.
    """
    versao = versao_do_motor(pasta_motor)
    if not re.fullmatch(r"\d+\.\d+\.\d+((rc|a)\d+)?", versao):
        return ""
    return VERSAO if versao.startswith(SERIE + ".") else versao


def como_obter(pasta_motor: Path) -> str:
    """Instrução em inglês para conseguir o ROCm com que o motor de uma pasta roda no Windows."""
    if versao := _versao_instalavel(pasta_motor):
        return f'install it with: & "{sys.executable}" -m napkin.rocm install --version {versao}'
    return f"set {VARIAVEL_ROCM} to the ROCm it was compiled with, or compile it again with 'napkin build'"


def garantir_para_motor(residente: Path) -> None:
    """Instala no Windows a versão do ROCm com que o motor baixado foi compilado, se nenhuma instalada serve.

    @param residente `napkin-resident.exe` do motor.
    @return None
    @throws SystemExit Se a instalação falhar.
    @llmdoc Só há o que fazer quando o motor é de outra série que não a padrão. Quando o recibo não diz uma versão que se
            possa instalar, só avisa: o pull do motor em si deu certo.
    """
    if not residente.is_file() or para_rodar_windows(residente) is not None:
        return
    if versao := _versao_instalavel(residente.parent):
        print(f"\nThe engine in {residente.parent} was compiled with ROCm {versao}, which is not installed yet.",
              flush=True)
        instalar(versao)
    else:
        _avisar(f"no ROCm of this machine runs the engine in {residente.parent}: {como_obter(residente.parent)}")


def tem_ferramentas(raiz: Path) -> bool:
    """Diz se uma raiz do ROCm tem tudo o que o `napkin build` usa.

    @param raiz Raiz do ROCm.
    @return bool No Windows, `clang.exe`, `lld-link.exe` e os cabeçalhos `hipccl` (só o devel os traz); no Linux, `clang++`.
    """
    llvm = raiz / "lib" / "llvm" / "bin"
    if eh_windows():
        return all((llvm / nome).is_file() for nome in ("clang.exe", "lld-link.exe")) and \
            (raiz / "include" / "hipccl").is_dir()
    return (llvm / "clang++").is_file()


def _raiz_devel(instalacao: Instalacao) -> Path | None:
    """Raiz de uma instalação por wheel com o devel aberto, abrindo-o na primeira vez; None sem o pacote devel.

    @throws SystemExit Se o pacote existe e não abre.
    @llmdoc Devel sem `libraries` é instalação interrompida (ele cria links para ela): conta como ausente. O
            `rocm_sdk` é chamado mesmo com a pasta já aberta: ele responde na hora e termina uma abertura interrompida.
    """
    site = instalacao.raiz.parent
    aberta = site / PACOTE_DEVEL
    if instalacao.python is None or not all(any(site.glob(f"rocm_sdk_{parte}-*.dist-info/RECORD"))
                                            for parte in ("devel", "libraries")):
        return None
    if instalacao.python != Path(sys.executable):
        _garantir_python(instalacao.python)
    if not tem_ferramentas(aberta):
        print(f"Unpacking the ROCm development files in {site} (first build only)", file=sys.stderr, flush=True)
    saida = subprocess.run([str(instalacao.python), "-m", "rocm_sdk", "path", "--root"], capture_output=True, text=True,
                           check=False)
    raiz = Path(saida.stdout.strip() or aberta)
    if saida.returncode != 0 or not tem_ferramentas(raiz):
        raise SystemExit(f"could not unpack the ROCm development files in {site}: "
                         f"{(saida.stderr.strip().splitlines() or ['build tools not found in ' + str(raiz)])[-1]}")
    return raiz


def avisar_sem_ferramentas(raiz: Path) -> None:
    """Avisa que a raiz de `$ROCM_PATH` não serve para o build, que então procura outro ROCm."""
    _avisar(f"{VARIAVEL_ROCM}={raiz} has no development files for the build; looking for another ROCm")


def para_compilar() -> Path | None:
    """Raiz do primeiro ROCm de `instalacoes()` com que dá para compilar.

    @return Path | None Raiz com as ferramentas do build, ou None se é preciso instalar.
    @throws SystemExit Se o devel instalado não abre.
    @llmdoc Com algum ROCm da série padrão instalado, um de outra série só serve por `$ROCM_PATH`: falta então o devel da
            série padrão, e não compilar com a antiga que sobrou no `.venv`.
    """
    todas = instalacoes()
    tem_padrao = any(i.da_serie_padrao() for i in todas)
    for instalacao in todas:
        escolhida = instalacao.python is None
        if not escolhida and tem_padrao and not instalacao.da_serie_padrao():
            continue
        if tem_ferramentas(instalacao.raiz):
            return instalacao.raiz
        if eh_windows() and escolhida:
            avisar_sem_ferramentas(instalacao.raiz)
        elif eh_windows() and (raiz := _raiz_devel(instalacao)) is not None:
            return raiz
    return None


@contextlib.contextmanager
def _trava_instalacao() -> Iterator[None]:
    """Deixa uma instalação por vez na pasta compartilhada, entre todos os clones; a segunda espera a primeira.

    @llmdoc O sistema solta a trava quando o processo termina, mesmo derrubado.
    """
    base = _base_compartilhada()
    base.mkdir(parents=True, exist_ok=True)
    with open(base / "install.lock", "a+b") as arquivo:
        while True:
            try:
                if eh_windows():
                    import msvcrt
                    arquivo.seek(0)
                    msvcrt.locking(arquivo.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):  # trava ocupada no Linux e no Windows
                _avisar(f"waiting for another ROCm install in {base} to finish")
                time.sleep(1)
            except OSError as erro:
                raise SystemExit(f"cannot lock {base / 'install.lock'}: {erro}") from None
        try:
            yield
        finally:
            if eh_windows():
                arquivo.seek(0)
                msvcrt.locking(arquivo.fileno(), msvcrt.LK_UNLCK, 1)


def _garantir_python(python: Path) -> None:
    """Cria o ambiente compartilhado de um interpretador, ou o refaz quando o Python que o criou saiu do lugar.

    @param python Interpretador da pasta compartilhada.
    @return None
    @throws SystemExit Se o ambiente não puder ser criado.
    @llmdoc Refazer não apaga o `site-packages`: o ROCm já baixado continua valendo.
    """
    pasta = python.parent.parent
    try:
        if subprocess.run([str(python), "-c", ""], capture_output=True, check=False).returncode == 0:
            return
    except OSError:
        pass
    # O venv não troca o interpretador que já está lá, nem quando ele é um atalho quebrado.
    with contextlib.suppress(OSError):
        for antigo in python.parent.glob("python*"):
            antigo.unlink()
    if subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(pasta)], check=False).returncode != 0:
        raise SystemExit(f"could not create the ROCm environment in {pasta}: delete that folder and try again")


def instalar(versao: str = VERSAO, devel: bool = False) -> Path:
    """Instala o ROCm na pasta compartilhada, ou acrescenta o que falta nela.

    @param versao Versão das wheels.
    @param devel Verdadeiro para incluir o pacote devel, que só o `napkin build` do Windows usa.
    @return Path Pasta compartilhada da versão.
    @throws SystemExit Se o ambiente não puder ser criado, o pip falhar ou o ROCm não aparecer depois.
    @llmdoc Repetir não baixa de novo: o pip mantém o que já está na versão pedida. O motor não usa as bibliotecas
            matemáticas da AMD: `libraries` só acompanha o devel, que ao abrir cria links para ela, e `device-gfx1151` fica
            de fora (no Windows, os caminhos dela passam de 260 caracteres dentro de `%LOCALAPPDATA%`).
    """
    pasta = pasta_compartilhada(versao)
    python = _python_de(pasta)
    print(f"Installing ROCm {versao}{' with the development files' if devel else ''} in {pasta} "
          "(shared by every NAPKIN clone)", flush=True)
    pacote = f"rocm{'[devel,libraries]' if devel else ''}=={versao}"
    with _trava_instalacao():
        _garantir_python(python)
        codigo = subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install", "--index-url",
                                 indice(versao), pacote], check=False).returncode
    if codigo != 0:
        raise SystemExit(f"ROCm {versao} install from {indice(versao)} failed (pip exit code {codigo})")
    if not any(i.python == python for i in compartilhadas()):
        raise SystemExit(f"ROCm {versao} not found in {pasta} after the install")
    return pasta


def instalar_para_compilar(modelo_id: str, sem_perguntar: bool) -> Path:
    """Pede e instala o que falta do ROCm para o `napkin build`.

    @param modelo_id Modelo do build, para a mensagem.
    @param sem_perguntar Verdadeiro com `--yes`.
    @return Path Raiz com as ferramentas do build.
    @throws SystemExit Se a pessoa recusar, sem terminal para perguntar ou se a instalação falhar.
    """
    falta = f"ROCm {VERSAO} development files" if eh_windows() else f"ROCm {VERSAO}"
    if not sem_perguntar:
        if not sys.stdin.isatty():
            raise SystemExit(f"napkin build needs the {falta}: run 'napkin build {modelo_id} --yes' to install them")
        print(f"napkin build needs the {falta}, installed once in {pasta_compartilhada()}.")
        if input("Install now? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            raise SystemExit(f"build cancelled: the {falta} are required")
    instalar(devel=eh_windows())
    raiz = next((r for i in compartilhadas() if i.versao == VERSAO
                 and (r := _raiz_devel(i) if eh_windows() else i.raiz) is not None and tem_ferramentas(r)), None)
    if raiz is None:
        raise SystemExit(f"build tools not found in {pasta_compartilhada()} after the install")
    return raiz


def principal(argv: list[str] | None = None) -> int:
    """Comando dos instaladores: `python -m napkin.rocm install`.

    @param argv Argumentos, ou None para os do processo.
    @return int 0 com o ROCm instalado.
    @throws SystemExit Argumento inválido ou falha da instalação.
    """
    analisador = argparse.ArgumentParser(prog="python -m napkin.rocm", description="Manage the shared ROCm of NAPKIN.")
    comandos = analisador.add_subparsers(dest="comando", required=True)
    comando = comandos.add_parser("install", help="install ROCm once, in a folder shared by every NAPKIN clone")
    comando.add_argument("--version", default=VERSAO, help=f"ROCm wheel version (default: {VERSAO})")
    comando.add_argument("--devel", action="store_true", help="also install the development files ('napkin build')")
    argumentos = analisador.parse_args(argv)
    instalar(argumentos.version, argumentos.devel)
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
