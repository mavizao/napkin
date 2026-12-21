"""Build nativo do motor no Windows e no Linux (`napkin build <id>`), 100% sem HSACO externo.

Responsabilidades:
- localizar as ferramentas: no Windows, ROCm SDK (`rocm-sdk path --root`), MSVC, Windows SDK e SDK do XRT;
  no Linux, o toolchain ROCm (`/opt/rocm` ou `$ROCM_PATH`), falhando com o comando de instalação do que faltar;
- compilar em paralelo a biblioteca compartilhada do motor (`napkin-engine.dll` / `libnapkin-engine.so`) e o
  residente dos pesos (`napkin-resident.exe` / `napkin-resident`) via `clang`/`clang++` com todas as macros do
  modelo em `models/catalog.json` (incluindo Qwen3.8, Qwen4 e Mistral 5 Nano);
- gravar a saída já com os nomes públicos em `kernels/<id>`, com o recibo (`build-receipt.tsv`) e os logs.

@package napkin
@llmdoc Todos os kernels gfx1151 do NAPKIN residem diretamente na biblioteca compartilhada do motor e no residente
        (nenhum `persistente.hsaco` é compilado ou exigido; `.hsaco` permanece exclusivo da frente MI300X/REDLINE).
        O build no Windows é reproduzível (`/Brepro` + pasta de preparo fixa `kernels\\<id>.compilando`). Só com as
        duas saídas prontas os arquivos vão para `kernels/<id>` com os nomes públicos, substituindo os anteriores, e a
        pasta de preparo é apagada. Textos para a pessoa em inglês; identificadores em português.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .cli import (NOME_DLL_MOTOR, NOME_EXECUTAVEL_RESIDENTE, PASTA_KERNELS_PADRAO, RAIZ, modelo_por_id)
from .plataforma import eh_windows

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
    ("mk395_motor.dll" if eh_windows() else "libnapkin-engine.so", NOME_DLL_MOTOR),
    ("residente_pesos.exe" if eh_windows() else "napkin-resident", NOME_EXECUTAVEL_RESIDENTE),
)
"""(nome interno no preparo, nome público em `kernels/<id>`) de cada saída."""

CADEIAS = (("dll",), ("resident",))
"""Passos do build agrupados em cadeias independentes, que rodam em paralelo."""

INSTALAR_MSVC_SDK = ('winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override '
                     '"--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')
"""Instala o MSVC e o Windows SDK (Build Tools, carga de trabalho C++ com os componentes recomendados)."""

INSTALAR_XRT = ("install the XRT SDK for Windows (include\\xrt and lib\\xrt_coreutil.lib) in C:\\Xilinx\\XRT, "
                "or set XILINX_XRT to its folder")
"""Como resolver a falta do SDK do XRT (o driver da NPU traz só a DLL)."""


@dataclass
class Ferramentas:
    """Caminhos das ferramentas de build.

    @llmdoc `sdk` é a raiz do ROCm SDK (devel no Windows; `/opt/rocm` ou `$ROCM_PATH` no Linux); `msvc`, `kit_um` e
            `xrt` são `None` no Linux Fase 1 (GPU pura sem XRT).
    """

    sdk: Path
    msvc: Path | None
    kit_um: Path | None
    xrt: Path | None


def pastas_lib() -> list[Path]:
    """Pastas da variável LIB do ambiente.

    @return list[Path] Pastas na ordem da variável (vazia sem LIB).
    @llmdoc É a mesma variável que o clang e o lld-link leem quando definida.
    """
    return [Path(p) for p in os.environ.get("LIB", "").split(os.pathsep) if p.strip()]


def localizar_msvc() -> Path | None:
    """Acha a pasta `lib\\x64` do MSVC.

    @return Path | None Pasta com `vcruntime.lib` e `delayimp.lib`, ou None sem MSVC.
    @llmdoc Primeiro pela LIB; senão pelo vswhere (Visual Studio ou Build Tools com o componente
            VC.Tools.x86.x64), na maior versão de `VC\\Tools\\MSVC`. `delayimp.lib` é exigida pelo
            `/DELAYLOAD:xrt_coreutil.dll` da DLL do motor.
    """
    for pasta in pastas_lib():
        if (pasta / "vcruntime.lib").is_file() and (pasta / "delayimp.lib").is_file():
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
    versoes = sorted(p.parent for p in (Path(instalacao) / "VC" / "Tools" / "MSVC").glob("*/lib/x64/vcruntime.lib")
                     if (p.parent / "delayimp.lib").is_file())
    return versoes[-1] if versoes else None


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


def tem_wheel_rocm_sdk() -> bool:
    """Informa se a wheel `rocm_sdk` está instalada no ambiente Python atual sem disparar descompactação.

    @return bool Verdadeiro quando `importlib.util.find_spec("rocm_sdk")` encontra o módulo.
    @llmdoc Usado no Linux por `faltas_ferramentas` e `napkin doctor` para reconhecer o ROCm instalado via wheel
            sem correr `rocm_sdk path --root` (que extrai ~2 GB na primeira chamada).
    """
    try:
        import importlib.util
        return importlib.util.find_spec("rocm_sdk") is not None
    except Exception:
        return False


def localizar_rocm_linux(permitir_extrair: bool = False) -> Path | None:
    """Localiza a raiz do ROCm instalado no Linux (`$ROCM_PATH`, `hipcc`, `/opt/rocm*`, `_rocm_sdk_*` ou `rocm_sdk`).

    @param permitir_extrair Verdadeiro somente no `napkin build` para permitir a descompactação única (~2 GB)
           via `python -m rocm_sdk path --root` sem timeout curto; falso em `doctor`/`faltas_ferramentas`.
    @return Path | None Pasta contendo `lib/llvm/bin/clang++`.
    @llmdoc Usado pelo build nativo Linux (Fase 1 GPU pura, sem `hipcc` nem `clang-offload-bundler`). Aceita tanto
            instalação de sistema (`/opt/rocm`, `/opt/rocm-*`) quanto os wheels oficiais `rocm[devel]` instalados no
            `.venv` (`_rocm_sdk_devel`, `_rocm_sdk_core`). Somente com `permitir_extrair=True` invoca
            `python -m rocm_sdk path --root` (sem timeout de 15 s que interromperia a extração inicial de ~2 GB).
    """
    candidatas: list[Path] = []
    if rocm_env := os.environ.get("ROCM_PATH", "").strip():
        candidatas.append(Path(rocm_env))
    hipcc = shutil.which("hipcc")
    if hipcc:
        candidatas.append(Path(hipcc).resolve().parent.parent)
    candidatas.append(Path("/opt/rocm"))
    opt = Path("/opt")
    if opt.is_dir():
        candidatas.extend(sorted(opt.glob("rocm-*"), reverse=True))
    try:
        import importlib.util
        for modulo in ("_rocm_sdk_devel", "_rocm_sdk_core"):
            espec = importlib.util.find_spec(modulo)
            if espec and espec.submodule_search_locations:
                candidatas.append(Path(list(espec.submodule_search_locations)[0]))
    except Exception:
        pass
    for raiz in candidatas:
        if (raiz / "lib" / "llvm" / "bin" / "clang++").is_file():
            return raiz
    if permitir_extrair and tem_wheel_rocm_sdk():
        print("Locating the ROCm SDK (the first run unpacks the development tools, ~2 GB)", flush=True)
        saida = subprocess.run([sys.executable, "-m", "rocm_sdk", "path", "--root"],
                               capture_output=True, text=True, check=False)
        if saida.returncode == 0 and saida.stdout.strip():
            raiz_sdk = Path(saida.stdout.strip())
            if (raiz_sdk / "lib" / "llvm" / "bin" / "clang++").is_file():
                return raiz_sdk
    return None


def faltas_ferramentas() -> list[str]:
    """Lista o que falta para compilar, sem tocar no ROCm SDK Windows nem descompactar a wheel no Linux.

    @return list[str] Uma linha por ferramenta ausente, com o comando ou o caminho para resolver.
    @llmdoc No Windows, confere MSVC, Windows SDK e XRT (sem expandir o ROCm SDK devel). No Linux, confere ROCm
            (`/opt/rocm`, `$ROCM_PATH` ou wheel `rocm_sdk` já instalada no `.venv`).
    """
    faltas = []
    if eh_windows():
        if localizar_msvc() is None or localizar_windows_sdk() is None:
            faltas.append(f"MSVC Build Tools and Windows SDK: {INSTALAR_MSVC_SDK}")
        if localizar_xrt() is None:
            faltas.append(f"XRT SDK: {INSTALAR_XRT}")
    else:
        if localizar_rocm_linux(permitir_extrair=False) is None and not tem_wheel_rocm_sdk():
            faltas.append("ROCm Linux toolchain (lib/llvm/bin/clang++): install ROCm in /opt/rocm, "
                          "run ./installer/install.sh --install-rocm-wheel, or set ROCM_PATH")
    return faltas


def raiz_rocm() -> Path:
    """Raiz do ROCm SDK devel deste ambiente.

    @return Path Pasta com `lib\\llvm\\bin\\clang.exe` e `lld-link.exe`.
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
    for exigido in (raiz / "lib" / "llvm" / "bin" / "clang.exe",
                    raiz / "lib" / "llvm" / "bin" / "lld-link.exe"):
        if not exigido.is_file():
            raise SystemExit(f"{exigido} not found in the ROCm SDK: run installer\\install.ps1 again")
    return raiz


def localizar_ferramentas() -> Ferramentas:
    """Localiza todas as ferramentas do build para Windows ou Linux.

    @return Ferramentas Caminhos encontrados.
    @throws SystemExit Com alguma ferramenta ausente (lista todas com como instalar).
    @llmdoc No Windows, confere MSVC, Windows SDK e XRT antes do ROCm; no Linux, usa o ROCm do sistema (`/opt/rocm`,
            `$ROCM_PATH` ou wheel `rocm_sdk` descompactada sob demanda) sem exigir MSVC nem XRT (Fase 1 GPU pura).
    """
    faltas = faltas_ferramentas()
    if faltas:
        raise SystemExit("missing build tools:\n  " + "\n  ".join(faltas))
    if eh_windows():
        return Ferramentas(sdk=raiz_rocm(), msvc=localizar_msvc(), kit_um=localizar_windows_sdk(), xrt=localizar_xrt())
    sdk = localizar_rocm_linux(permitir_extrair=True)
    if sdk is None:
        raise SystemExit("ROCm Linux toolchain (lib/llvm/bin/clang++) not found after inspecting rocm_sdk: "
                         "install ROCm in /opt/rocm, run ./installer/install.sh --install-rocm-wheel, or set ROCM_PATH")
    return Ferramentas(sdk=sdk, msvc=None, kit_um=None, xrt=None)


def _resolver_alvo_libamdhip64_linux(sdk: Path) -> Path | None:
    """Verifica se `<sdk>/lib/libamdhip64.so` existe; se faltar, escolhe a `libamdhip64.so.*` versionada para o shim.

    @param sdk Raiz real do ROCm SDK no Linux (ex.: `/opt/rocm` ou `_rocm_sdk_core`).
    @return Path | None `None` quando `<sdk>/lib/libamdhip64.so` já existe e é válido; senão o alvo versionado.
    @throws SystemExit Se `libamdhip64.so` estiver ausente/quebrado e não houver `libamdhip64.so.*` em `sdk / 'lib'`.
    @llmdoc Função pura (sem escrita em disco), compartilhada entre `--dry-run` e `preparar_sdk_linux`.
    """
    lib_dir = sdk / "lib"
    if (lib_dir / "libamdhip64.so").exists():
        return None
    candidatas = [p for p in lib_dir.glob("libamdhip64.so.*") if p.is_file()]
    if not candidatas:
        raise SystemExit(f"{lib_dir / 'libamdhip64.so'} not found and no versioned libamdhip64.so.* in {lib_dir}")
    return min(candidatas, key=lambda p: (len(p.name.split(".")), p.name))


def preparar_sdk_linux(sdk: Path, preparo: Path) -> Path:
    """Garante `<sdk>/lib/libamdhip64.so` para o `--hip-link` no Linux, criando shim de symlinks se a wheel omitir.

    @param sdk Raiz real do ROCm SDK no Linux (ex.: `/opt/rocm` ou `_rocm_sdk_core`).
    @param preparo Pasta temporária do build onde o shim (se necessário) será criado e removido ao final.
    @return Path O próprio `sdk` se `lib/libamdhip64.so` existir; senão a raiz do shim em `preparo / 'rocm-sdk-shim'`.
    @throws SystemExit Se não existir `libamdhip64.so` nem nenhuma `libamdhip64.so.*` versionada em `sdk / 'lib'`.
    @llmdoc A wheel Python Linux `rocm-sdk-core` empacota `libamdhip64.so.7` sem o symlink unversioned `libamdhip64.so`
            que `clang++ --hip-link` abre diretamente sob `--rocm-path`/`--hip-path`. O shim espelha `sdk` e `sdk/lib`
            por symlinks em `preparo` sem tocar em `site-packages` (ignorando eventual `libamdhip64.so` quebrado em
            `sdk/lib`); `-Wl,-rpath` continua apontando para `sdk / 'lib'`.
    """
    alvo = _resolver_alvo_libamdhip64_linux(sdk)
    if alvo is None:
        return sdk
    lib_dir = sdk / "lib"
    shim = preparo / "rocm-sdk-shim"
    if shim.exists():
        shutil.rmtree(shim)
    shim_lib = shim / "lib"
    shim_lib.mkdir(parents=True)
    for entrada in sdk.iterdir():
        if entrada.name == "lib":
            continue
        (shim / entrada.name).symlink_to(entrada)
    for entrada in lib_dir.iterdir():
        if entrada.name == "libamdhip64.so":
            continue
        (shim_lib / entrada.name).symlink_to(entrada)
    (shim_lib / "libamdhip64.so").symlink_to(alvo.resolve())
    return shim


def argv_comum_host(f: Ferramentas, sdk_hip: Path | None = None) -> list[str]:
    """Início comum do argv do compilador host+HIP para a biblioteca do motor e o residente.

    @param f Ferramentas.
    @param sdk_hip Raiz opcional de shim para `--hip-path`/`--rocm-path` no Linux (padrão `f.sdk`).
    @return list[str] Driver, alvo, caminhos do SDK, otimização e avisos.
    @llmdoc Windows usa `clang.exe --driver-mode=g++`; Linux usa `clang++ -x hip`.
    """
    if eh_windows():
        return [str(f.sdk / "lib" / "llvm" / "bin" / "clang.exe"), "--driver-mode=g++", f"--offload-arch={ALVO_GPU}",
                f"--hip-path={f.sdk}", f"--rocm-path={f.sdk}",
                f"--rocm-device-lib-path={f.sdk / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
                "-O3", "-Rpass-analysis=kernel-resource-usage", "-std=c++20", "-Wno-unused-command-line-argument"]
    raiz_hip = sdk_hip or f.sdk
    return [str(f.sdk / "lib" / "llvm" / "bin" / "clang++"), "-x", "hip", f"--offload-arch={ALVO_GPU}",
            f"--hip-path={raiz_hip}", f"--rocm-path={raiz_hip}",
            f"--rocm-device-lib-path={f.sdk / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
            "-O3", "-Rpass-analysis=kernel-resource-usage", "-std=c++20", "-Wno-unused-command-line-argument"]


def argv_ligacao(f: Ferramentas, sdk_hip: Path | None = None) -> list[str]:
    """Trecho do argv com includes do HIP e ligação para o SO atual.

    @param f Ferramentas.
    @param sdk_hip Raiz opcional de shim para `-L` no Linux (padrão `f.sdk`); `-Wl,-rpath` usa sempre `f.sdk / 'lib'`.
    @return list[str] Argumentos de include e de ligação.
    @llmdoc Windows usa XRT include + `lld-link.exe` com `/Brepro`; Linux Fase 1 liga contra `libamdhip64`/`libhiprtc`
            com `-Wl,-rpath` apontando para o `f.sdk / 'lib'` permanente sem exigir XRT.
    """
    if eh_windows():
        return [f"-I{FONTES}", f"-I{f.sdk / 'include' / 'hipccl'}", "-idirafter", str(f.xrt / "include"),
                "-fuse-ld=lld", f"--ld-path={f.sdk / 'lib' / 'llvm' / 'bin' / 'lld-link.exe'}", "-Wl,/Brepro",
                f"-L{f.sdk / 'lib'}", "--hip-link"]
    raiz_hip = sdk_hip or f.sdk
    return [f"-I{FONTES}", f"-I{f.sdk / 'include'}", f"-L{raiz_hip / 'lib'}", f"-Wl,-rpath,{f.sdk / 'lib'}",
            "--hip-link"]


def argv_dll(f: Ferramentas, macros: list[str], saida: Path, sdk_hip: Path | None = None) -> list[str]:
    """Argv do compilador que gera a biblioteca compartilhada do motor (`napkin-engine.dll` ou `libnapkin-engine.so`).

    @param f Ferramentas.
    @param macros Macros do modelo.
    @param saida Caminho da biblioteca compartilhada.
    @param sdk_hip Raiz opcional de shim para ligação Linux (padrão `f.sdk`).
    @return list[str] Argv completo.
    @llmdoc Windows liga `xrt_coreutil.lib` com `/DELAYLOAD:xrt_coreutil.dll` e `delayimp.lib`. Linux compila com
            `-shared -fPIC -fvisibility=hidden` sem XRT (Fase 1 GPU pura), `-lcrypto` e `-lrt` (Clang não emite
            `STB_GNU_UNIQUE`, dispensando a flag GCC-only `-fno-gnu-unique`).
    """
    if eh_windows():
        return [*argv_comum_host(f), *(f"-D{m}" for m in MACROS_FIXAS), *argv_ligacao(f), "-shared", *macros,
                "-Wl,/DELAYLOAD:xrt_coreutil.dll",
                str(f.kit_um / "dxcore.lib"), str(f.kit_um / "Gdi32.Lib"),
                str(FONTES / "host_win" / "mk395_motor_hip.hip"), str(f.xrt / "lib" / "xrt_coreutil.lib"),
                str(f.msvc / "delayimp.lib"), str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]
    return [*argv_comum_host(f, sdk_hip), *argv_ligacao(f, sdk_hip), "-shared", "-fPIC", "-fvisibility=hidden",
            *macros, str(FONTES / "host_win" / "mk395_motor_hip.hip"),
            "-lcrypto", "-lrt", "-ldl", "-pthread", "-o", str(saida)]


def argv_residente(f: Ferramentas, macros: list[str], saida: Path, sdk_hip: Path | None = None) -> list[str]:
    """Argv do compilador que gera o executável do residente dos pesos (`napkin-resident.exe` ou `napkin-resident`).

    @param f Ferramentas.
    @param macros Macros do modelo.
    @param saida Caminho do executável.
    @param sdk_hip Raiz opcional de shim para ligação Linux (padrão `f.sdk`).
    @return list[str] Argv completo.
    @llmdoc Não liga `xrt_coreutil` em nenhuma plataforma (carga opcional em runtime).
    """
    if eh_windows():
        return [*argv_comum_host(f), *(f"-D{m}" for m in MACROS_FIXAS), *macros, *argv_ligacao(f),
                str(f.kit_um / "dxcore.lib"), str(f.kit_um / "Gdi32.Lib"),
                str(FONTES / "host_win" / "residente_pesos.hip"),
                str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]
    return [*argv_comum_host(f, sdk_hip), *macros, *argv_ligacao(f, sdk_hip),
            str(FONTES / "host_win" / "residente_pesos.hip"),
            "-ldl", "-pthread", "-o", str(saida)]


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

    @return str Hash do HEAD, ou "no-git" sem git ou fora de um clone.
    @llmdoc Só lê; o build não depende do git.
    """
    git = shutil.which("git")
    if git is None:
        return "no-git"
    saida = subprocess.run([git, "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True, check=False)
    return saida.stdout.strip() if saida.returncode == 0 and saida.stdout.strip() else "no-git"


def versao_clang(f: Ferramentas) -> str:
    """Primeira linha do `clang --version`.

    @param f Ferramentas.
    @return str Versão do compilador.
    @throws SystemExit Se o clang não responder.
    @llmdoc Vai para o recibo.
    """
    clang = f.sdk / "lib" / "llvm" / "bin" / ("clang.exe" if eh_windows() else "clang++")
    saida = subprocess.run([str(clang), "--version"], capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, check=False)
    if saida.returncode != 0:
        raise SystemExit(f"{clang.name} --version failed: {saida.stderr.strip()}")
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
            usuário como `%USERPROFILE%` (Windows) ou `<HOME>` (POSIX).
    @llmdoc A troca é sem diferenciar maiúsculas (caminhos do Windows) e da pasta mais longa para a mais curta, para
            o ambiente dentro do clone virar `<NAPKIN>\\.venv` e não ficar meio trocado. O recibo serve de registro
            e vai no pacote do release, então não leva o nome do usuário nem pastas da máquina que compilou.
    """
    def _adicionar(caminho_raw: str | None, marcador: str) -> None:
        if not caminho_raw:
            return
        resolvido = Path(caminho_raw).resolve()
        if len(resolvido.parts) < 2:
            return
        s = str(resolvido)
        if s not in {t[0] for t in trocas}:
            trocas.append((s, marcador))

    trocas: list[tuple[str, str]] = []
    _adicionar(sys.prefix, "<python-env>")
    _adicionar(str(RAIZ), "<NAPKIN>")
    _adicionar(os.environ.get("USERPROFILE"), "%USERPROFILE%")
    _adicionar(os.environ.get("HOME"), "<HOME>")
    try:
        _adicionar(str(Path.home()), "%USERPROFILE%" if eh_windows() else "<HOME>")
    except RuntimeError:
        pass
    for pasta, marcador in sorted(trocas, key=lambda t: len(t[0]), reverse=True):
        texto = re.sub(re.escape(pasta), lambda _: marcador, texto, flags=re.IGNORECASE)
    return texto


def build(modelo_id: str, ensaio: bool) -> int:
    """Compila o motor de um modelo e instala a saída em `kernels\\<id>`.

    @param modelo_id Id do catálogo.
    @param ensaio Verdadeiro com `--dry-run`: localiza as ferramentas e imprime os argv, sem compilar.
    @return int 0 com o build instalado (ou os argv impressos).
    @throws SystemExit Modelo desconhecido, ferramenta ausente ou falha de compilação.
    @llmdoc As duas saídas (`dll` e `resident`) são independentes e compilam em paralelo (`CADEIAS`): nenhum
            `persistente.hsaco` é gerado. Falha em qualquer cadeia espera a outra terminar e lista todas as falhas.
            O recibo lista data, modelo, commit, origem anônima (`origem_build`), versão do ROCm SDK e do clang,
            pastas das ferramentas, os argv anonimizados (`anonimizar`) e o SHA-256 de cada saída pública.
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
    if ensaio:
        alvo_shim = None if eh_windows() else _resolver_alvo_libamdhip64_linux(f.sdk)
        sdk_hip = (preparo / "rocm-sdk-shim") if alvo_shim is not None else None
        passos = [("dll", argv_dll(f, macros, preparo / SAIDAS[0][0], sdk_hip)),
                  ("resident", argv_residente(f, macros, preparo / SAIDAS[1][0], sdk_hip))]
        formatar = subprocess.list2cmdline if eh_windows() else shlex.join
        if alvo_shim is not None and sdk_hip is not None:
            print(f"shim\t{sdk_hip / 'lib' / 'libamdhip64.so'} -> {alvo_shim.resolve()}")
        for nome, argv in passos:
            print(f"{nome}\t{formatar(argv)}")
        return 0
    if preparo.exists():
        print(f"Removing the leftover of a previous build: {preparo}")
        shutil.rmtree(preparo)
    preparo.mkdir(parents=True)
    sdk_hip = None if eh_windows() else preparar_sdk_linux(f.sdk, preparo)
    passos = [("dll", argv_dll(f, macros, preparo / SAIDAS[0][0], sdk_hip)),
              ("resident", argv_residente(f, macros, preparo / SAIDAS[1][0], sdk_hip))]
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
    if eh_windows():
        rocm_sdk_ver = metadata.version("rocm-sdk-core")
        formatar_argv = subprocess.list2cmdline
    else:
        arq_ver = f.sdk / ".info" / "version"
        rocm_sdk_ver = (arq_ver.read_text(encoding="utf-8", errors="replace").strip()
                        if arq_ver.is_file() else anonimizar(str(f.sdk)))
        formatar_argv = shlex.join
    linhas = [f"data\t{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
              f"modelo\t{modelo['id']}", f"commit\t{commit_repositorio()}", f"origem\t{origem_build()}",
              f"rocm_sdk\t{rocm_sdk_ver}", f"clang\t{versao_clang(f)}",
              f"msvc\t{anonimizar(str(f.msvc)) if f.msvc else 'n/a'}",
              f"windows_sdk\t{anonimizar(str(f.kit_um)) if f.kit_um else 'n/a'}",
              f"xrt\t{anonimizar(str(f.xrt)) if f.xrt else 'n/a'}"]
    linhas += [f"argv_{nome}\t{anonimizar(formatar_argv(argv))}" for nome, argv in passos]
    for interno, publico in SAIDAS:
        (preparo / interno).replace(destino / publico)
        linhas.append(f"sha256\t{sha256(destino / publico)}  {publico}")
    (destino / NOME_RECIBO).write_text("\n".join(linhas) + "\n", encoding="utf-8")
    shutil.rmtree(preparo)
    print(f"Build ready in {destino}")
    return 0
