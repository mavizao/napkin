"""Build nativo do motor no Windows (`napkin build <id>`), sem WSL nem bash.

Responsabilidades:
- localizar as ferramentas: o ROCm SDK do ambiente (`rocm-sdk path --root`, que expande o pacote devel na primeira
  vez), o MSVC, o Windows SDK e o SDK do XRT, falhando com o comando de instalação de cada um que faltar;
- compilar o objeto de código da GPU (`hipcc.exe --genco` e `clang-offload-bundler.exe`), a DLL do motor e o
  residente dos pesos (`clang.exe` com `lld-link.exe`), com as macros do modelo em `models/catalog.json`;
- gravar a saída já com os nomes públicos em `kernels\\<id>`, com o recibo (versões, ferramentas, argv e SHA-256) e
  os logs de compilação.

@package napkin
@llmdoc Só roda no Windows. Os argv repetem os da receita bash que este módulo substituiu (mesmos argumentos, na
        mesma ordem, mais `/Brepro` no lld-link). O build é reproduzível: mesmas fontes, mesma pasta do repositório e
        mesmo SDK dão os mesmos SHA-256, porque a pasta de preparo tem nome fixo (o `__hip_cuid` que o clang grava
        no código de GPU deriva dos caminhos) e o cabeçalho PE leva um hash no lugar da hora. A compilação acontece
        na pasta de preparo `kernels\\<id>.compilando`, irmã de `kernels\\<id>`, com os nomes internos do build (`persistente.hsaco`,
        `mk395_motor.dll`, `residente_pesos.exe`: o nome da DLL fica gravado na tabela de exportação); só com os três
        prontos os arquivos vão para `kernels\\<id>` com os nomes públicos, substituindo os anteriores, e a pasta de
        preparo é apagada com o que sobrou nela (a biblioteca de importação `mk395_motor.lib` que o lld-link grava
        junto com a DLL, que o motor não usa: ele carrega a DLL pelo caminho). Falha deixa a pasta de preparo com os
        logs para diagnóstico. MSVC e Windows SDK são achados pelas variáveis INCLUDE/LIB
        (como o clang os acha) ou, sem elas, pelo vswhere e pelo registro do Windows Kits; o XRT, por XILINX_XRT ou
        `C:\\Xilinx\\XRT`. Textos para a pessoa em inglês; identificadores em português.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .cli import (NOME_CODIGO_GPU, NOME_DLL_MOTOR, NOME_EXECUTAVEL_RESIDENTE, PASTA_KERNELS_PADRAO, RAIZ,
                  modelo_por_id)

FONTES = RAIZ / "kernels"
"""Raiz das fontes do motor (`host_win`, `native/gfx1151`, `referencias`)."""

ALVO_GPU = "gfx1151"
"""Arquitetura da GPU (Radeon 8060S)."""

MACROS_FIXAS = ("_ENABLE_EXTENDED_ALIGNED_STORAGE=1",)
"""Macros de todo build da DLL e do residente."""

NOME_RECIBO = "build-receipt.tsv"
"""Recibo gravado em `kernels\\<id>`."""

NOME_LOGS = "build-logs"
"""Pasta dos logs de compilação dentro de `kernels\\<id>`."""

SAIDAS = (
    ("persistente.hsaco", NOME_CODIGO_GPU),
    ("mk395_motor.dll", NOME_DLL_MOTOR),
    ("residente_pesos.exe", NOME_EXECUTAVEL_RESIDENTE),
)
"""(nome interno no preparo, nome público em `kernels\\<id>`) de cada saída."""

CADEIAS = (("hsaco", "hsaco-unbundle"), ("dll",), ("resident",))
"""Passos do build agrupados em cadeias independentes, que rodam em paralelo; dentro da cadeia, em sequência."""

INSTALAR_MSVC_SDK = ('winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override '
                     '"--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')
"""Instala o MSVC e o Windows SDK (Build Tools, carga de trabalho C++ com os componentes recomendados)."""

INSTALAR_XRT = ("install the XRT SDK for Windows (include\\xrt and lib\\xrt_coreutil.lib) in C:\\Xilinx\\XRT, "
                "or set XILINX_XRT to its folder")
"""Como resolver a falta do SDK do XRT (o driver da NPU traz só a DLL)."""


@dataclass
class Ferramentas:
    """Caminhos das ferramentas de build.

    @llmdoc `sdk` é a raiz do ROCm SDK devel; `kit_um` é a pasta `um\\x64` do Windows SDK com `dxcore.lib`.
    """

    sdk: Path
    msvc: Path
    kit_um: Path
    xrt: Path


def pastas_lib() -> list[Path]:
    """Pastas da variável LIB do ambiente.

    @return list[Path] Pastas na ordem da variável (vazia sem LIB).
    @llmdoc É a mesma variável que o clang e o lld-link leem quando definida.
    """
    return [Path(p) for p in os.environ.get("LIB", "").split(os.pathsep) if p.strip()]


def localizar_msvc() -> Path | None:
    """Acha a pasta `lib\\x64` do MSVC.

    @return Path | None Pasta com `vcruntime.lib`, ou None sem MSVC.
    @llmdoc Primeiro pela LIB; senão pelo vswhere (Visual Studio ou Build Tools com o componente
            VC.Tools.x86.x64), na maior versão de `VC\\Tools\\MSVC`.
    """
    for pasta in pastas_lib():
        if (pasta / "vcruntime.lib").is_file():
            return pasta
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    saida = subprocess.run([str(vswhere), "-products", "*", "-latest", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True, check=False)
    instalacao = saida.stdout.strip()
    if saida.returncode != 0 or not instalacao:
        return None
    versoes = sorted((Path(instalacao) / "VC" / "Tools" / "MSVC").glob("*/lib/x64/vcruntime.lib"))
    return versoes[-1].parent if versoes else None


def localizar_windows_sdk() -> Path | None:
    """Acha a pasta `um\\x64` do Windows SDK.

    @return Path | None Pasta com `dxcore.lib`, ou None sem Windows SDK.
    @llmdoc Primeiro pela LIB; senão pelo registro `KitsRoot10`, na maior versão que tem `dxcore.lib`.
    """
    for pasta in pastas_lib():
        if (pasta / "dxcore.lib").is_file():
            return pasta
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows Kits\Installed Roots") as chave:
            raiz_kits = Path(winreg.QueryValueEx(chave, "KitsRoot10")[0])
    except OSError:
        return None
    versoes = sorted((raiz_kits / "Lib").glob("*/um/x64/dxcore.lib"))
    return versoes[-1].parent if versoes else None


def localizar_xrt() -> Path | None:
    """Acha o SDK do XRT.

    @return Path | None Pasta com `include\\xrt` e `lib\\xrt_coreutil.lib`, ou None.
    @llmdoc XILINX_XRT (variável do instalador do XRT) ou `C:\\Xilinx\\XRT`.
    """
    pasta = Path(os.environ.get("XILINX_XRT", r"C:\Xilinx\XRT"))
    if (pasta / "include" / "xrt").is_dir() and (pasta / "lib" / "xrt_coreutil.lib").is_file():
        return pasta
    return None


def faltas_ferramentas() -> list[str]:
    """Lista o que falta para compilar, sem tocar no ROCm SDK.

    @return list[str] Uma linha por ferramenta ausente, com o comando ou o caminho para resolver.
    @llmdoc Usado pelo `napkin doctor`: não chama o `rocm-sdk` (que expandiria 2 GB na primeira vez); o ROCm SDK é
            conferido pela checagem Python/ROCm do doctor.
    """
    faltas = []
    if localizar_msvc() is None or localizar_windows_sdk() is None:
        faltas.append(f"MSVC Build Tools and Windows SDK: {INSTALAR_MSVC_SDK}")
    if localizar_xrt() is None:
        faltas.append(f"XRT SDK: {INSTALAR_XRT}")
    return faltas


def raiz_rocm() -> Path:
    """Raiz do ROCm SDK devel deste ambiente.

    @return Path Pasta com `bin\\hipcc.exe` e `lib\\llvm\\bin`.
    @throws SystemExit Sem o pacote devel ou sem alguma ferramenta usada no build.
    @llmdoc `rocm-sdk path --root` expande o `_devel.tar` do pacote na primeira chamada (vários minutos, ~2 GB).
    """
    print("Locating the ROCm SDK (the first run unpacks the development tools, ~2 GB)", flush=True)
    saida = subprocess.run([sys.executable, "-m", "rocm_sdk", "path", "--root"], capture_output=True, text=True,
                           check=False)
    if saida.returncode != 0 or not saida.stdout.strip():
        raise SystemExit(f"ROCm SDK not found in this environment ({saida.stderr.strip()}): "
                         r"run installer\install.ps1")
    raiz = Path(saida.stdout.strip())
    for exigido in (raiz / "bin" / "hipcc.exe", raiz / "lib" / "llvm" / "bin" / "clang.exe",
                    raiz / "lib" / "llvm" / "bin" / "clang-offload-bundler.exe",
                    raiz / "lib" / "llvm" / "bin" / "lld-link.exe"):
        if not exigido.is_file():
            raise SystemExit(f"{exigido} not found in the ROCm SDK: run installer\\install.ps1 again")
    return raiz


def localizar_ferramentas() -> Ferramentas:
    """Localiza todas as ferramentas do build.

    @return Ferramentas Caminhos encontrados.
    @throws SystemExit Fora do Windows, ou com alguma ferramenta ausente (lista todas com como instalar).
    @llmdoc Confere MSVC, Windows SDK e XRT antes do ROCm, para não expandir o SDK quando o build não vai rodar.
    """
    if os.name != "nt":
        raise SystemExit("napkin build runs on Windows only")
    faltas = faltas_ferramentas()
    if faltas:
        raise SystemExit("missing build tools:\n  " + "\n  ".join(faltas))
    return Ferramentas(sdk=raiz_rocm(), msvc=localizar_msvc(), kit_um=localizar_windows_sdk(), xrt=localizar_xrt())


def argv_hsaco(f: Ferramentas, macros: list[str], bundle: Path) -> list[str]:
    """Argv do `hipcc.exe` que gera o bundle do objeto de código da GPU.

    @param f Ferramentas.
    @param macros Macros do modelo (`-D...`).
    @param bundle Arquivo de saída.
    @return list[str] Argv completo.
    @llmdoc Mesmos argumentos da receita bash, com o SDK do Windows no lugar do SDK do WSL.
    """
    return [str(f.sdk / "bin" / "hipcc.exe"), "--genco", f"--offload-arch={ALVO_GPU}", "-O2", "-std=c++17",
            f"--rocm-path={f.sdk}", f"--hip-path={f.sdk}",
            f"--rocm-device-lib-path={f.sdk / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
            "--gpu-max-threads-per-block=128", f"-I{FONTES / 'native' / ALVO_GPU}", f"-I{FONTES}",
            str(FONTES / "native" / ALVO_GPU / "persistente.hip"), *macros, "-o", str(bundle)]


def argv_desempacotar(f: Ferramentas, bundle: Path, hsaco: Path) -> list[str]:
    """Argv do `clang-offload-bundler.exe` que extrai o objeto de código do gfx1151.

    @param f Ferramentas.
    @param bundle Bundle gerado pelo hipcc.
    @param hsaco Arquivo de saída.
    @return list[str] Argv completo.
    @llmdoc Mesmo alvo da receita bash (`hipv4-amdgcn-amd-amdhsa--gfx1151`).
    """
    return [str(f.sdk / "lib" / "llvm" / "bin" / "clang-offload-bundler.exe"), "--unbundle", "--type=o",
            f"--targets=hipv4-amdgcn-amd-amdhsa--{ALVO_GPU}", f"--input={bundle}", f"--output={hsaco}"]


def argv_comum_host(f: Ferramentas) -> list[str]:
    """Início comum do argv do `clang.exe` para a DLL e o residente.

    @param f Ferramentas.
    @return list[str] Driver, alvo, caminhos do SDK, otimização e avisos.
    @llmdoc Parte idêntica nos dois argv da receita bash.
    """
    return [str(f.sdk / "lib" / "llvm" / "bin" / "clang.exe"), "--driver-mode=g++", f"--offload-arch={ALVO_GPU}",
            f"--hip-path={f.sdk}", f"--rocm-path={f.sdk}",
            f"--rocm-device-lib-path={f.sdk / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
            "-O3", "-Rpass-analysis=kernel-resource-usage", "-std=c++20", "-Wno-unused-command-line-argument"]


def argv_ligacao(f: Ferramentas) -> list[str]:
    """Trecho do argv do `clang.exe` com includes do HIP e do XRT e o lld-link do SDK.

    @param f Ferramentas.
    @return list[str] Argumentos de include e de ligação.
    @llmdoc Parte idêntica nos dois argv da receita bash, mais `/Brepro`: o lld-link grava no cabeçalho PE um hash do
            conteúdo em vez da hora, para o build ser reproduzível.
    """
    return [f"-I{FONTES}", f"-I{f.sdk / 'include' / 'hipccl'}", "-idirafter", str(f.xrt / "include"),
            "-fuse-ld=lld", f"--ld-path={f.sdk / 'lib' / 'llvm' / 'bin' / 'lld-link.exe'}", "-Wl,/Brepro",
            f"-L{f.sdk / 'lib'}", "--hip-link"]


def argv_dll(f: Ferramentas, macros: list[str], saida: Path) -> list[str]:
    """Argv do `clang.exe` que gera a DLL do motor.

    @param f Ferramentas.
    @param macros Macros do modelo.
    @param saida Caminho da DLL.
    @return list[str] Argv completo.
    @llmdoc Ordem da receita bash: macros fixas, includes e ligação, `-shared`, macros do modelo, bibliotecas e fonte.
    """
    return [*argv_comum_host(f), *(f"-D{m}" for m in MACROS_FIXAS), *argv_ligacao(f), "-shared", *macros,
            str(f.kit_um / "dxcore.lib"), str(f.kit_um / "Gdi32.Lib"),
            str(FONTES / "host_win" / "mk395_motor_hip.hip"), str(f.xrt / "lib" / "xrt_coreutil.lib"),
            str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]


def argv_residente(f: Ferramentas, macros: list[str], saida: Path) -> list[str]:
    """Argv do `clang.exe` que gera o residente dos pesos.

    @param f Ferramentas.
    @param macros Macros do modelo.
    @param saida Caminho do executável.
    @return list[str] Argv completo.
    @llmdoc Ordem da receita bash: macros fixas e do modelo antes dos includes; sem `-shared`.
    """
    return [*argv_comum_host(f), *(f"-D{m}" for m in MACROS_FIXAS), *macros, *argv_ligacao(f),
            str(f.kit_um / "dxcore.lib"), str(f.kit_um / "Gdi32.Lib"),
            str(FONTES / "host_win" / "residente_pesos.hip"), str(f.xrt / "lib" / "xrt_coreutil.lib"),
            str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]


def compilar(nome: str, argv: list[str], preparo: Path) -> None:
    """Executa um passo do build com o log em `preparo`.

    @param nome Nome do passo (vira `compilar-<nome>.log`).
    @param argv Argv do passo.
    @param preparo Pasta de preparo (diretório de trabalho e destino do log).
    @return None
    @throws SystemExit Se o processo sair com erro, apontando o log.
    @llmdoc Sem entrada padrão; saída padrão e de erro juntas no log. Chamado em paralelo pelas cadeias de `build`.
    """
    log = preparo / f"compilar-{nome}.log"
    print(f"Compiling {nome} (log: {log})", flush=True)
    with log.open("w", encoding="utf-8") as arquivo:
        processo = subprocess.run(argv, cwd=preparo, stdout=arquivo, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, check=False)
    if processo.returncode != 0:
        raise SystemExit(f"{nome} failed ({processo.returncode}); see {log}")


def sha256(caminho: Path) -> str:
    """SHA-256 de um arquivo.

    @param caminho Arquivo.
    @return str Hash em hexadecimal.
    @llmdoc Lido em blocos de 1 MiB.
    """
    resumo = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(2**20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def commit_repositorio() -> str:
    """Commit do repositório, para o recibo.

    @return str Hash do HEAD, ou "sem-git" sem git ou fora de um clone.
    @llmdoc Só lê; o build não depende do git.
    """
    git = shutil.which("git")
    if git is None:
        return "sem-git"
    saida = subprocess.run([git, "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True, check=False)
    return saida.stdout.strip() if saida.returncode == 0 and saida.stdout.strip() else "sem-git"


def versao_clang(f: Ferramentas) -> str:
    """Primeira linha do `clang.exe --version`.

    @param f Ferramentas.
    @return str Versão do compilador.
    @throws SystemExit Se o clang não responder.
    @llmdoc Vai para o recibo.
    """
    saida = subprocess.run([str(f.sdk / "lib" / "llvm" / "bin" / "clang.exe"), "--version"], capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, check=False)
    if saida.returncode != 0:
        raise SystemExit(f"clang.exe --version failed: {saida.stderr.strip()}")
    return saida.stdout.splitlines()[0]


def origem_build() -> str:
    """Identificador anônimo de onde o build foi feito: esta máquina, este clone e este ambiente Python.

    @return str 16 dígitos hexadecimais do SHA-256 do nome da máquina, da pasta do clone e do `sys.prefix`.
    @llmdoc Vai para o recibo no lugar de caminhos e nomes; o `pull` compara com ele para saber se o build de
            `kernels\\<id>` é deste clone (`release.build_local`) sem que o recibo publicado revele a máquina.
    """
    texto = "|".join((socket.gethostname(), str(RAIZ.resolve()), str(Path(sys.prefix).resolve()))).lower()
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]


def anonimizar(texto: str) -> str:
    """Troca no texto do recibo as pastas locais por marcadores.

    @param texto Caminho ou linha de comando.
    @return str Texto com a pasta do clone como `<NAPKIN>`, o ambiente Python como `<python-env>` e a pasta do
            usuário como `%USERPROFILE%`.
    @llmdoc A troca é sem diferenciar maiúsculas (caminhos do Windows) e da pasta mais longa para a mais curta, para
            o ambiente dentro do clone virar `<NAPKIN>\\.venv` e não ficar meio trocado. O recibo serve de registro
            e vai no pacote do release, então não leva o nome do usuário nem pastas da máquina que compilou.
    """
    trocas = [(str(Path(sys.prefix).resolve()), "<python-env>"), (str(RAIZ.resolve()), "<NAPKIN>")]
    perfil = os.environ.get("USERPROFILE")
    if perfil:
        trocas.append((str(Path(perfil).resolve()), "%USERPROFILE%"))
    for pasta, marcador in sorted(trocas, key=lambda t: len(t[0]), reverse=True):
        texto = re.sub(re.escape(pasta), lambda _: marcador, texto, flags=re.IGNORECASE)
    return texto


def build(modelo_id: str, ensaio: bool) -> int:
    """Compila o motor de um modelo e instala a saída em `kernels\\<id>`.

    @param modelo_id Id do catálogo.
    @param ensaio Verdadeiro com `--dry-run`: localiza as ferramentas e imprime os argv, sem compilar.
    @return int 0 com o build instalado (ou os argv impressos).
    @throws SystemExit Modelo desconhecido, ferramenta ausente ou falha de compilação.
    @llmdoc As três saídas são independentes e compilam em paralelo (`CADEIAS`): o tempo total é o da DLL, uma
            unidade de compilação única que o clang compila numa thread só. Falha em qualquer cadeia espera as outras
            terminarem e lista todas as falhas. O recibo lista data, modelo, commit, a origem anônima do build
            (`origem_build`), versão do ROCm SDK e do clang, pastas do MSVC, do Windows SDK e do XRT e os argv (com as
            pastas locais trocadas por marcadores, `anonimizar`) e o SHA-256 de cada saída com o nome público.
    """
    from concurrent.futures import ThreadPoolExecutor
    from importlib import metadata
    modelo = modelo_por_id(modelo_id)
    macros = modelo.get("build_macros")
    if not isinstance(macros, list) or not all(isinstance(m, str) for m in macros):
        raise SystemExit(f"{modelo['id']}: 'build_macros' missing or invalid in models/catalog.json")
    f = localizar_ferramentas()
    destino = PASTA_KERNELS_PADRAO / modelo["id"]
    preparo = PASTA_KERNELS_PADRAO / f"{modelo['id']}.compilando"
    bundle, hsaco = preparo / "persistente.bundle", preparo / SAIDAS[0][0]
    passos = [("hsaco", argv_hsaco(f, macros, bundle)), ("hsaco-unbundle", argv_desempacotar(f, bundle, hsaco)),
              ("dll", argv_dll(f, macros, preparo / SAIDAS[1][0])),
              ("resident", argv_residente(f, macros, preparo / SAIDAS[2][0]))]
    if ensaio:
        for nome, argv in passos:
            print(f"{nome}\t{subprocess.list2cmdline(argv)}")
        return 0
    if preparo.exists():
        print(f"Removing the leftover of a previous build: {preparo}")
        shutil.rmtree(preparo)
    preparo.mkdir(parents=True)
    argv_por_nome = dict(passos)

    def rodar_cadeia(cadeia: tuple[str, ...]) -> str | None:
        """Compila uma cadeia de passos em sequência.

        @param cadeia Nomes dos passos, na ordem.
        @return str | None Mensagem da falha, ou None com a cadeia compilada.
        @llmdoc Converte o SystemExit de `compilar` em mensagem, para a thread principal juntar as falhas.
        """
        try:
            for nome in cadeia:
                compilar(nome, argv_por_nome[nome], preparo)
        except SystemExit as erro:
            return str(erro)
        return None

    with ThreadPoolExecutor(max_workers=len(CADEIAS)) as executor:
        falhas = [m for m in executor.map(rodar_cadeia, CADEIAS) if m is not None]
    if falhas:
        raise SystemExit("build failed:\n  " + "\n  ".join(falhas))
    bundle.unlink()
    for interno, _ in SAIDAS:
        if not (preparo / interno).is_file() or (preparo / interno).stat().st_size == 0:
            raise SystemExit(f"{preparo / interno} was not written; see the logs in {preparo}")
    destino.mkdir(parents=True, exist_ok=True)
    logs = destino / NOME_LOGS
    if logs.exists():
        shutil.rmtree(logs)
    logs.mkdir()
    for log in preparo.glob("compilar-*.log"):
        log.replace(logs / log.name)
    linhas = [f"data\t{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
              f"modelo\t{modelo['id']}", f"commit\t{commit_repositorio()}", f"origem\t{origem_build()}",
              f"rocm_sdk\t{metadata.version('rocm-sdk-core')}", f"clang\t{versao_clang(f)}",
              f"msvc\t{anonimizar(str(f.msvc))}", f"windows_sdk\t{anonimizar(str(f.kit_um))}",
              f"xrt\t{anonimizar(str(f.xrt))}"]
    linhas += [f"argv_{nome}\t{anonimizar(subprocess.list2cmdline(argv))}" for nome, argv in passos]
    for interno, publico in SAIDAS:
        (preparo / interno).replace(destino / publico)
        linhas.append(f"sha256\t{sha256(destino / publico)}  {publico}")
    (destino / NOME_RECIBO).write_text("\n".join(linhas) + "\n", encoding="utf-8")
    shutil.rmtree(preparo)
    print(f"Build ready in {destino}")
    return 0
