"""Build nativo do motor no Windows e no Linux (`napkin build <id>`), 100% sem HSACO externo.

Responsabilidades:
- localizar as ferramentas: no Windows, ROCm SDK, MSVC, Windows SDK e SDK do XRT; no Linux, o toolchain ROCm
  (`/opt/rocm` ou `$ROCM_PATH`), falhando com o comando de instalação do que faltar;
- pedir e instalar o que falta do ROCm para compilar (no Windows, o pacote devel), que os instaladores não trazem;
- compilar em paralelo a biblioteca compartilhada do motor (`napkin-engine.dll` / `libnapkin-engine.so`) e o
  residente dos pesos (`napkin-resident.exe` / `napkin-resident`) via `clang`/`clang++` com todas as macros do
  modelo em `models/catalog.json` (incluindo Qwen3.8, Qwen4 e Mistral 5 Nano);
- gravar a saída já com os nomes públicos em `kernels/<id>`, com o recibo (`build-receipt.tsv`) e os logs.

@package napkin
@llmdoc Todos os kernels gfx1151 do NAPKIN residem diretamente na biblioteca compartilhada do motor e no residente
        (nenhum `persistente.hsaco` é compilado ou exigido; `.hsaco` permanece exclusivo da frente MI300X/REDLINE).
        O build é reproduzível em qualquer pasta, com o mesmo ROCm e as mesmas ferramentas: `/Brepro` no Windows e fontes
        relativas com `-cuid` fixo nos dois sistemas (`argv_fonte`). Só com as duas saídas prontas os arquivos vão para `kernels/<id>` com os nomes públicos, substituindo os anteriores, e a
        pasta de preparo é apagada. Textos para a pessoa em inglês; identificadores em português.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .cli import (NOME_DLL_MOTOR, NOME_EXECUTAVEL_RESIDENTE, PASTA_DADOS_RESIDENTE, PASTA_KERNELS_PADRAO, RAIZ,
                  modelo_por_id)
from . import rocm
from .plataforma import eh_windows
from .residente import NOME_REGISTRO, gravar_texto_atomico, residente_registrado_vivo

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

NOME_MARCADOR_TROCA = "TROCA_EM_ANDAMENTO"
"""Marcador WAL gravado antes de mover binários e removido após troca ou rollback completo."""


def troca_incompleta_pendente(backup: Path) -> bool:
    """Diz se `backup` guarda uma troca interrompida ou um rollback incompleto com arquivos reais.

    @param backup Pasta `anterior` onde ficam os arquivos antigos durante a troca.
    @return bool True apenas quando `TROCA_EM_ANDAMENTO` existe e há ao menos um outro arquivo de backup em `backup`.
    @llmdoc Evita falso bloqueio se um marcador órfão sobrar sem arquivos de backup (por exemplo após rollback completo
            com erro transitório ao apagar o marcador).
    """
    marcador = backup / NOME_MARCADOR_TROCA
    if not marcador.exists():
        return False
    try:
        return any(item.name != NOME_MARCADOR_TROCA for item in backup.iterdir())
    except OSError:
        return True


def gravar_marcador_troca(marcador: Path, modelo_id: str) -> None:
    """Grava atomicamente o marcador WAL `TROCA_EM_ANDAMENTO` antes de mover qualquer arquivo.

    @param marcador Caminho do marcador dentro da pasta de backup.
    @param modelo_id Identificador do modelo.
    @return None
    @throws SystemExit Se a gravação atômica falhar (sem deixar marcador parcial no disco).
    @llmdoc Usa `gravar_texto_atomico` (`.tmp` + `fsync` + `os.replace`) para que `ENOSPC` nunca crie um marcador
            vazio ou parcial antes do primeiro `replace`.
    """
    try:
        gravar_texto_atomico(marcador, f"modelo={modelo_id}\n")
    except OSError as erro:
        raise SystemExit(f"cannot write swap marker {marcador} ({erro})") from None


def limpar_marcador_troca(marcador: Path, pasta_limpeza: Path) -> None:
    """Remove o marcador WAL e a pasta temporária após troca ou rollback completos, tolerando bloqueio transitório.

    @param marcador Caminho do marcador `TROCA_EM_ANDAMENTO`.
    @param pasta_limpeza Pasta de backup/staging a remover com `ignore_errors=True`.
    @return None
    @llmdoc Captura `OSError` no `unlink` com aviso em `stderr` para que um antivírus/indexador segurando o marcador
            nunca aborte com traceback um build/pull já instalado nem mascare a mensagem de rollback concluído.
    """
    try:
        marcador.unlink(missing_ok=True)
    except OSError as erro:
        print(
            f"Warning: could not remove swap marker {marcador} ({erro}); remove it manually if needed",
            file=sys.stderr,
        )
    shutil.rmtree(pasta_limpeza, ignore_errors=True)

SAIDAS = (
    ("mk395_motor.dll" if eh_windows() else "libnapkin-engine.so", NOME_DLL_MOTOR),
    ("residente_pesos.exe" if eh_windows() else "napkin-resident", NOME_EXECUTAVEL_RESIDENTE),
)
"""(nome interno no preparo, nome público em `kernels/<id>`) de cada saída."""

CADEIAS = (("dll",), ("resident",))
"""Passos do build agrupados em cadeias independentes, que rodam em paralelo."""

TUS_DLL_QWEN = (
    ("dll-host", FONTES / "host_win" / "mk395_motor_hip.hip"),
    ("dll-prefill-denso", FONTES / "host_win" / "tu" / "tu_prefill_denso.hip"),
    ("dll-verify-v1", FONTES / "host_win" / "tu" / "tu_verify_v1.hip"),
    ("dll-verify-v2", FONTES / "host_win" / "tu" / "tu_verify_v2.hip"),
    ("dll-verify-v34", FONTES / "host_win" / "tu" / "tu_verify_v3_v4.hip"),
    ("dll-draft-v1", FONTES / "host_win" / "tu" / "tu_draft_v1.hip"),
    ("dll-draft-v2", FONTES / "host_win" / "tu" / "tu_draft_v2.hip"),
    ("dll-draft-v3", FONTES / "host_win" / "tu" / "tu_draft_v3.hip"),
    ("dll-draft-v4", FONTES / "host_win" / "tu" / "tu_draft_v4.hip"),
    ("dll-adapt-df2", FONTES / "host_win" / "tu" / "tu_adaptativo_dflash2.hip"),
    ("dll-visao", FONTES / "host_win" / "tu" / "tu_visao_qwen.hip"),
)
"""Unidades de tradução `.hip` independentes compiladas em paralelo para os modelos Qwen."""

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
    """Localiza a raiz do ROCm instalado no Linux (`rocm.instalacoes`, `hipcc`, `/opt/rocm-*` ou `rocm_sdk`).

    @param permitir_extrair Verdadeiro somente no `napkin build` para permitir a descompactação única (~2 GB)
           via `python -m rocm_sdk path --root` sem timeout curto; falso em `doctor`/`faltas_ferramentas`.
    @return Path | None Pasta contendo `lib/llvm/bin/clang++`.
    @llmdoc Usado pelo build nativo Linux (Fase 1 GPU pura, sem `hipcc` nem `clang-offload-bundler`). Aceita tanto
            instalação de sistema quanto as wheels da AMD, na mesma ordem de quem roda o motor (`rocm.instalacoes`);
            `hipcc` e `/opt/rocm-*` só valem na falta delas. Somente com `permitir_extrair=True` invoca
            `python -m rocm_sdk path --root` (sem timeout de 15 s que interromperia a extração inicial de ~2 GB).
    """
    candidatas = [i.raiz for i in rocm.instalacoes()]
    if os.environ.get(rocm.VARIAVEL_ROCM) and candidatas and not rocm.tem_ferramentas(candidatas[0]):
        rocm.avisar_sem_ferramentas(candidatas[0])
    hipcc = shutil.which("hipcc")
    if hipcc:
        candidatas.append(Path(hipcc).resolve().parent.parent)
    opt = Path("/opt")
    if opt.is_dir():
        candidatas.extend(sorted(opt.glob("rocm-*"), reverse=True))
    try:
        import importlib.util
        espec = importlib.util.find_spec("_rocm_sdk_devel")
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
    """Lista o que falta para compilar e o próprio `napkin build` não instala.

    @return list[str] Uma linha por ferramenta ausente, com o comando ou o caminho para resolver.
    @llmdoc No Windows, confere MSVC, Windows SDK e XRT. O ROCm não entra: o build pede e instala o que falta dele
            (`sdk_para_compilar`).
    """
    faltas = []
    if eh_windows():
        if localizar_msvc() is None or localizar_windows_sdk() is None:
            faltas.append(f"MSVC Build Tools and Windows SDK: {INSTALAR_MSVC_SDK}")
        if localizar_xrt() is None:
            faltas.append(f"XRT SDK: {INSTALAR_XRT}")
    return faltas


def sdk_para_compilar(modelo_id: str, ensaio: bool, sem_perguntar: bool) -> Path:
    """Raiz do ROCm do build, pedindo para instalar o que falta.

    @param modelo_id Modelo do build, para as mensagens.
    @param ensaio Verdadeiro com `--dry-run`, que nunca instala nada.
    @param sem_perguntar Verdadeiro com `--yes`: instala sem perguntar.
    @return Path Raiz com o compilador (no Windows, também com os cabeçalhos do devel).
    @throws SystemExit Falta o ROCm no `--dry-run`, a pessoa recusou ou a instalação falhou.
    @llmdoc O ROCm achado de outra série é usado, com aviso: vale a escolha de quem definiu `$ROCM_PATH`.
    """
    sdk = rocm.para_compilar() if eh_windows() else localizar_rocm_linux(permitir_extrair=True)
    if sdk is None:
        if ensaio:
            raise SystemExit(f"ROCm {rocm.VERSAO} for compiling is not installed: 'napkin build {modelo_id}' (without "
                             "--dry-run) offers to install it")
        sdk = rocm.instalar_para_compilar(modelo_id, sem_perguntar)
    usado = rocm.Instalacao(sdk, rocm.versao_de(sdk), None)
    # No --dry-run a saída padrão é só a lista de comandos.
    print(f"Compiling with {usado.descricao()}"
          + ("" if usado.da_serie_padrao() else f" (NAPKIN is tested with ROCm {rocm.SERIE})"),
          file=sys.stderr if ensaio else sys.stdout, flush=True)
    return sdk


def localizar_ferramentas(modelo_id: str, ensaio: bool, sem_perguntar: bool) -> Ferramentas:
    """Localiza todas as ferramentas do build para Windows ou Linux.

    @param modelo_id Modelo do build, para as mensagens.
    @param ensaio Verdadeiro com `--dry-run`.
    @param sem_perguntar Verdadeiro com `--yes`.
    @return Ferramentas Caminhos encontrados.
    @throws SystemExit Com alguma ferramenta ausente (lista todas com como instalar) ou sem o ROCm do build.
    @llmdoc No Windows, confere MSVC, Windows SDK e XRT antes do ROCm, para não baixar o ROCm de um build que não vai
            rodar; no Linux, só o ROCm é usado, sem MSVC nem XRT (Fase 1 GPU pura).
    """
    faltas = faltas_ferramentas()
    if faltas:
        raise SystemExit("missing build tools:\n  " + "\n  ".join(faltas))
    sdk = sdk_para_compilar(modelo_id, ensaio, sem_perguntar)
    if eh_windows():
        return Ferramentas(sdk=sdk, msvc=localizar_msvc(), kit_um=localizar_windows_sdk(), xrt=localizar_xrt())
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


def argv_fonte(fonte: Path) -> list[str]:
    """Fonte `.hip` no argv, sem nada que dependa da pasta do clone.

    @param fonte Arquivo `.hip` dentro de FONTES.
    @return list[str] `-cuid` fixo da unidade e o caminho dela relativo à pasta de preparo, onde os passos rodam.
    @llmdoc Mantém o build igual em qualquer pasta, para o SHA-256 poder ser comparado com o do release. Sem isso o clang
            põe no binário dois resumos do caminho: o `__hip_cuid_*` e, no Windows, o nome dos namespaces anônimos.
    """
    return [f"-cuid=napkin_{fonte.stem}", str(Path("..") / fonte.relative_to(FONTES))]


def argv_objeto_dll(f: Ferramentas, macros: list[str], fonte: Path, objeto: Path,
                    sdk_hip: Path | None = None) -> list[str]:
    """Argv do compilador para gerar um objeto relocável (`.obj`/`.o`) de uma TU `.hip` da DLL do motor.

    @param f Ferramentas.
    @param macros Macros do modelo.
    @param fonte Arquivo `.hip` da unidade de tradução.
    @param objeto Caminho do objeto `.obj` (Windows) ou `.o` (Linux) de saída.
    @param sdk_hip Raiz opcional de shim para `--hip-path`/`--rocm-path` no Linux (padrão `f.sdk`).
    @return list[str] Argv completo da compilação `-c`.
    @llmdoc Cada TU embute seu próprio fatbin gfx1151 sem `-fgpu-rdc` e é ligada depois em `argv_ligar_dll`.
    """
    if eh_windows():
        return [*argv_comum_host(f), *(f"-D{m}" for m in MACROS_FIXAS),
                f"-I{FONTES}", f"-I{f.sdk / 'include' / 'hipccl'}", "-idirafter", str(f.xrt / "include"),
                *macros, "-c", *argv_fonte(fonte), "-o", str(objeto)]
    return [*argv_comum_host(f, sdk_hip), f"-I{FONTES}", f"-I{f.sdk / 'include'}",
            "-fPIC", "-fvisibility=hidden", *macros, "-c", *argv_fonte(fonte), "-o", str(objeto)]


def argv_ligar_dll(f: Ferramentas, objetos: list[Path], saida: Path,
                   sdk_hip: Path | None = None) -> list[str]:
    """Argv do linker (`--hip-link -shared`) juntando os objetos `.obj`/`.o` na biblioteca compartilhada do motor.

    @param f Ferramentas.
    @param objetos Objetos compilados por `argv_objeto_dll`.
    @param saida Caminho da biblioteca compartilhada (`mk395_motor.dll` ou `libnapkin-engine.so`).
    @param sdk_hip Raiz opcional de shim para `--hip-path`/`--rocm-path` no Linux (padrão `f.sdk`).
    @return list[str] Argv completo da ligação.
    @llmdoc Mantém `/DELAYLOAD:xrt_coreutil.dll` e `/Brepro` no Windows e `-Wl,-rpath` para `f.sdk / 'lib'` no Linux.
            Omite `-x hip` na ligação Linux para que os arquivos `.o` sejam passados direto ao linker.
    """
    if eh_windows():
        return [str(f.sdk / "lib" / "llvm" / "bin" / "clang.exe"), "--driver-mode=g++",
                f"--offload-arch={ALVO_GPU}", f"--hip-path={f.sdk}", f"--rocm-path={f.sdk}",
                *argv_ligacao(f), "-shared", *(str(obj) for obj in objetos),
                "-Wl,/DELAYLOAD:xrt_coreutil.dll",
                str(f.kit_um / "dxcore.lib"), str(f.kit_um / "Gdi32.Lib"),
                str(f.xrt / "lib" / "xrt_coreutil.lib"), str(f.msvc / "delayimp.lib"),
                str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]
    raiz_hip = sdk_hip or f.sdk
    return [str(f.sdk / "lib" / "llvm" / "bin" / "clang++"), f"--offload-arch={ALVO_GPU}",
            f"--hip-path={raiz_hip}", f"--rocm-path={raiz_hip}",
            *argv_ligacao(f, sdk_hip), "-shared", "-fPIC", "-fvisibility=hidden",
            *(str(obj) for obj in objetos), "-lcrypto", "-lrt", "-ldl", "-pthread", "-o", str(saida)]


def usa_build_paralelo_tu(macros: list[str]) -> bool:
    """Indica se o modelo compila a biblioteca do motor fatiada em TUs `.hip` paralelas.

    @param macros Macros de compilação do modelo (`build_macros` do catálogo).
    @return bool Verdadeiro para modelos Qwen (9 TUs paralelas); falso para Mistral 5 Nano (TU única leve).
    """
    return not any("MK395_MODELO_MISTRAL5_NANO" in m for m in macros)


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
                *argv_fonte(FONTES / "host_win" / "mk395_motor_hip.hip"), str(f.xrt / "lib" / "xrt_coreutil.lib"),
                str(f.msvc / "delayimp.lib"), str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]
    return [*argv_comum_host(f, sdk_hip), *argv_ligacao(f, sdk_hip), "-shared", "-fPIC", "-fvisibility=hidden",
            *macros, *argv_fonte(FONTES / "host_win" / "mk395_motor_hip.hip"),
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
                *argv_fonte(FONTES / "host_win" / "residente_pesos.hip"),
                str(f.kit_um / "bcrypt.lib"), "-o", str(saida)]
    return [*argv_comum_host(f, sdk_hip), *macros, *argv_ligacao(f, sdk_hip),
            *argv_fonte(FONTES / "host_win" / "residente_pesos.hip"),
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


def _processo_posix_usando_alvos(alvos: set[Path]) -> tuple[int, str] | None:
    """No POSIX/Linux, procura um processo vivo executando ou mapeando algum binário em `alvos`.

    @param alvos Caminhos resolvidos dos binários públicos em `destino`.
    @return tuple[int, str] | None `(pid, caminho)` do primeiro processo encontrado, ou `None`.
    @llmdoc Cobre a janela TOCTOU em que `napkin-resident` já foi iniciado e está carregando pesos antes de gravar
            `compartilhado.json`: no Linux, `os.replace` sobre executável aberto sucede, então sem esta checagem um
            build ou `napkin pull` poderia substituir `libnapkin-engine.so`/`napkin-resident` durante a carga.
    """
    if eh_windows() or not Path("/proc").is_dir():
        return None
    alvos_str = {str(p) for p in alvos}
    meu_pid = os.getpid()
    try:
        entradas = list(os.scandir("/proc"))
    except OSError:
        return None
    for entrada in entradas:
        if not entrada.name.isdigit():
            continue
        pid = int(entrada.name)
        if pid == meu_pid:
            continue
        try:
            exe_raw = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            continue
        exe_limpo = exe_raw[:-10] if exe_raw.endswith(" (deleted)") else exe_raw
        try:
            exe_res = str(Path(exe_limpo).resolve())
        except OSError:
            exe_res = exe_limpo
        if exe_res in alvos_str:
            return pid, exe_res
        try:
            with open(f"/proc/{pid}/maps", "r", encoding="utf-8", errors="ignore") as maps:
                for linha in maps:
                    for alvo in alvos_str:
                        if alvo in linha:
                            return pid, alvo
        except OSError:
            continue
    return None


def exigir_sem_residente_em_uso(modelo_id: str, destino: Path, *, acao: str = "build") -> None:
    """Recusa sobrescrever ou compilar sobre um modelo cujo residente registrado ou processo POSIX está vivo.

    @param modelo_id Identificador do modelo em `models/catalog.json`.
    @param destino Pasta pública de saída (`kernels/<id>`).
    @param acao Verbo em inglês para a mensagem de erro (`"build"` ou `"update"`).
    @return None
    @throws SystemExit Se `dados/residente/compartilhado.json` registrar um residente vivo usando este modelo/destino
            ou, no Linux/POSIX, se algum processo em `/proc` estiver executando ou mapeando os binários de `destino`.
    @llmdoc Evita desperdiçar minutos de compilação ou download e impede que o motor novo seja pareado com um
            residente antigo no Windows ou no Linux (inclusive durante a carga inicial antes de `compartilhado.json`
            ser gravado).
    """
    alvos_destino = {(destino / publico).resolve() for _, publico in SAIDAS}
    registro = PASTA_DADOS_RESIDENTE / NOME_REGISTRO
    vivo = residente_registrado_vivo(registro)
    if vivo is not None:
        try:
            dados = json.loads(registro.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            dados = None
        if isinstance(dados, dict):
            caminhos_vivos = {
                Path(str(dados[chave])).resolve()
                for chave in ("residente_exe", "motor_dll")
                if dados.get(chave)
            }
            if dados.get("modelo") == modelo_id or bool(alvos_destino & caminhos_vivos):
                raise SystemExit(
                    f"cannot {acao} {modelo_id} while its resident is running "
                    f"(PID {vivo['PID']}, registry {registro}): unload it first with 'napkin resident --stop'"
                )
    em_uso = _processo_posix_usando_alvos(alvos_destino)
    if em_uso is not None:
        pid, caminho = em_uso
        raise SystemExit(
            f"cannot {acao} {modelo_id} while a process is using {caminho} "
            f"(PID {pid}): stop the running resident or server first"
        )


def _exigir_sem_residente_em_uso(modelo_id: str, destino: Path) -> None:
    """Atalho interno para `exigir_sem_residente_em_uso(..., acao="build")`.

    @param modelo_id Identificador do modelo em `models/catalog.json`.
    @param destino Pasta pública de saída (`kernels/<id>`).
    @return None
    @throws SystemExit Se o residente deste modelo estiver em execução.
    @llmdoc Mantido para compatibilidade com chamadas internas do módulo `build`.
    """
    exigir_sem_residente_em_uso(modelo_id, destino, acao="build")


def _instalar_saidas_com_rollback(modelo_id: str, preparo: Path, destino: Path, linhas_recibo: list[str]) -> None:
    """Instala todas as saídas compiladas, o recibo e os logs em `destino` com rollback em caso de falha.

    @param modelo_id Identificador do modelo em `models/catalog.json`.
    @param preparo Pasta temporária `kernels/<id>.compilando` contendo as novas saídas e logs.
    @param destino Pasta pública `kernels/<id>`.
    @param linhas_recibo Cabeçalho e linhas `argv_*` do `build-receipt.tsv` (os `sha256` são apensados numa cópia).
    @return None
    @throws SystemExit Se um residente vivo usar o destino ou qualquer troca de arquivo (binários ou
            `build-receipt.tsv`) falhar; tenta restaurar os arquivos anteriores e informa explicitamente qualquer
            falha de restauração preservando o backup.
    @llmdoc Prepara o novo `build-receipt.tsv` em `preparo` (com `fsync`) antes de tocar em `destino`. No Windows,
            testa abertura de escrita (`r+b`) nos binários e no recibo existentes antes de mover qualquer arquivo.
            Em seguida move os arquivos antigos para `preparo/anterior` e instala os novos (residente, motor e
            `build-receipt.tsv` por último) dentro do mesmo bloco `try`/rollback. Se o rollback falhar em algum
            arquivo, `preparo/anterior` é preservado e relatado na mensagem de erro. Só depois atualiza `build-logs`
            e remove `preparo` (tolerando `OSError` nos logs com aviso em `stderr`).
    """
    _exigir_sem_residente_em_uso(modelo_id, destino)
    hashes = [(interno, publico, sha256(preparo / interno)) for interno, publico in SAIDAS]
    linhas_finais = list(linhas_recibo)
    for _, publico, digest in hashes:
        linhas_finais.append(f"sha256\t{digest}  {publico}")
    recibo_preparo = preparo / NOME_RECIBO
    try:
        gravar_texto_atomico(recibo_preparo, "\n".join(linhas_finais) + "\n")
    except OSError as erro:
        raise SystemExit(f"cannot write build receipt {recibo_preparo} ({erro})") from None

    itens = list(reversed(SAIDAS)) + [(NOME_RECIBO, NOME_RECIBO)]
    destino.mkdir(parents=True, exist_ok=True)
    if eh_windows():
        for _, publico in itens:
            alvo = destino / publico
            if alvo.exists():
                try:
                    with open(alvo, "r+b"):
                        pass
                except OSError as erro:
                    raise SystemExit(
                        f"cannot replace {alvo} ({erro}); stop any running resident or server using {destino} and retry"
                    ) from None
    backup = preparo / "anterior"
    marcador_troca = backup / NOME_MARCADOR_TROCA
    if troca_incompleta_pendente(backup):
        raise SystemExit(
            f"a previous build swap did not complete in {backup}; restore or remove it before building {modelo_id}"
        )
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    backup.mkdir(parents=True, exist_ok=True)
    gravar_marcador_troca(marcador_troca, modelo_id)
    movidos_backup: list[str] = []
    instalados: list[tuple[str, str]] = []
    try:
        for _, publico in itens:
            alvo = destino / publico
            if alvo.exists():
                alvo.replace(backup / publico)
                movidos_backup.append(publico)
        for interno, publico in itens:
            (preparo / interno).replace(destino / publico)
            instalados.append((interno, publico))
    except OSError as erro:
        falhas_rollback: list[str] = []
        for interno, publico in reversed(instalados):
            try:
                (destino / publico).replace(preparo / interno)
            except OSError as erro_rb:
                falhas_rollback.append(f"revert {publico}: {erro_rb}")
        for publico in reversed(movidos_backup):
            try:
                (backup / publico).replace(destino / publico)
            except OSError as erro_rb:
                falhas_rollback.append(f"restore {publico}: {erro_rb}")
        if falhas_rollback:
            raise SystemExit(
                f"cannot install build outputs into {destino} ({erro}); rollback was incomplete "
                f"({'; '.join(falhas_rollback)}); previous files remain backed up in {backup}"
            ) from None
        limpar_marcador_troca(marcador_troca, backup)
        raise SystemExit(
            f"cannot install build outputs into {destino} ({erro}); previous files were restored; "
            f"stop any running resident or server using {destino} and retry"
        ) from None
    limpar_marcador_troca(marcador_troca, backup)
    logs = destino / NOME_LOGS
    try:
        logs_novo = preparo / NOME_LOGS
        logs_novo.mkdir(exist_ok=True)
        for log in preparo.glob("compilar-*.log"):
            log.replace(logs_novo / log.name)
        if logs.exists():
            shutil.rmtree(logs)
        logs_novo.replace(logs)
    except OSError as erro:
        print(f"Warning: could not update {logs} ({erro}); build logs remain in {preparo}", file=sys.stderr)
        return
    shutil.rmtree(preparo, ignore_errors=True)


def build(modelo_id: str, ensaio: bool, sem_perguntar: bool = False) -> int:
    """Compila o motor de um modelo e instala a saída em `kernels\\<id>`.

    @param modelo_id Id do catálogo.
    @param ensaio Verdadeiro com `--dry-run`: localiza as ferramentas e imprime os argv, sem compilar.
    @param sem_perguntar Verdadeiro com `--yes`: instala o que falta do ROCm sem perguntar.
    @return int 0 com o build instalado (ou os argv impressos).
    @throws SystemExit Modelo desconhecido, ferramenta ausente ou falha de compilação.
    @llmdoc As duas saídas (`dll` e `resident`) são independentes e compilam em paralelo (`CADEIAS`): nenhum
            `persistente.hsaco` é gerado. Falha em qualquer cadeia espera a outra terminar e lista todas as falhas.
            O recibo lista data, modelo, commit, origem anônima (`origem_build`), versão do ROCm SDK e do clang,
            pastas das ferramentas, os argv anonimizados (`anonimizar`) e o SHA-256 de cada saída pública.
    """
    from concurrent.futures import ThreadPoolExecutor
    modelo = modelo_por_id(modelo_id)
    macros = modelo.get("build_macros")
    if not isinstance(macros, list) or not all(isinstance(m, str) for m in macros):
        raise SystemExit(f"{modelo['id']}: 'build_macros' missing or invalid in models/catalog.json")
    f = localizar_ferramentas(modelo["id"], ensaio, sem_perguntar)
    destino = PASTA_KERNELS_PADRAO / modelo["id"]
    preparo = PASTA_KERNELS_PADRAO / f"{modelo['id']}.compilando"
    ext_obj = ".obj" if eh_windows() else ".o"
    paralelo_tu = usa_build_paralelo_tu(macros)

    def montar_passos(sdk_hip_ativo: Path | None) -> tuple[list[tuple[str, list[str]]], tuple[str, list[str]] | None]:
        """Monta os passos paralelos (compilações `-c` + `resident`) e o passo opcional de ligação final `dll-link`."""
        if not paralelo_tu:
            return ([("dll", argv_dll(f, macros, preparo / SAIDAS[0][0], sdk_hip_ativo)),
                     ("resident", argv_residente(f, macros, preparo / SAIDAS[1][0], sdk_hip_ativo))], None)
        objetos: list[Path] = []
        passos_comp: list[tuple[str, list[str]]] = []
        for nome_tu, fonte_tu in TUS_DLL_QWEN:
            obj = preparo / f"{nome_tu}{ext_obj}"
            objetos.append(obj)
            passos_comp.append((nome_tu, argv_objeto_dll(f, macros, fonte_tu, obj, sdk_hip_ativo)))
        passos_comp.append(("resident", argv_residente(f, macros, preparo / SAIDAS[1][0], sdk_hip_ativo)))
        passo_link = ("dll-link", argv_ligar_dll(f, objetos, preparo / SAIDAS[0][0], sdk_hip_ativo))
        return passos_comp, passo_link

    if ensaio:
        alvo_shim = None if eh_windows() else _resolver_alvo_libamdhip64_linux(f.sdk)
        sdk_hip = (preparo / "rocm-sdk-shim") if alvo_shim is not None else None
        passos_comp, passo_link = montar_passos(sdk_hip)
        todos_passos = passos_comp + ([passo_link] if passo_link else [])
        formatar = subprocess.list2cmdline if eh_windows() else shlex.join
        if alvo_shim is not None and sdk_hip is not None:
            print(f"shim\t{sdk_hip / 'lib' / 'libamdhip64.so'} -> {alvo_shim.resolve()}")
        for nome, argv in todos_passos:
            print(f"{nome}\t{formatar(argv)}")
        return 0
    _exigir_sem_residente_em_uso(modelo["id"], destino)
    backup_pendente = preparo / "anterior"
    if troca_incompleta_pendente(backup_pendente):
        raise SystemExit(
            f"a previous build swap did not complete in {backup_pendente}; "
            f"restore or remove it before building {modelo['id']}"
        )
    if preparo.exists():
        print(f"Removing the leftover of a previous build: {preparo}")
        shutil.rmtree(preparo)
    preparo.mkdir(parents=True)
    sdk_hip = None if eh_windows() else preparar_sdk_linux(f.sdk, preparo)
    passos_comp, passo_link = montar_passos(sdk_hip)
    todos_passos = passos_comp + ([passo_link] if passo_link else [])

    def rodar_um(item: tuple[str, list[str]]) -> str | None:
        """Executa um passo de compilação, convertendo `SystemExit` em mensagem para consolidação paralela."""
        nome, argv = item
        try:
            compilar(nome, argv, preparo)
        except SystemExit as erro:
            return str(erro)
        return None

    trabalhadores = min(len(passos_comp), max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=trabalhadores) as executor:
        falhas = [m for m in executor.map(rodar_um, passos_comp) if m is not None]
    if falhas:
        raise SystemExit("build failed:\n  " + "\n  ".join(falhas))
    if passo_link is not None:
        compilar(passo_link[0], passo_link[1], preparo)
    for interno, _ in SAIDAS:
        if not (preparo / interno).is_file() or (preparo / interno).stat().st_size == 0:
            raise SystemExit(f"{preparo / interno} was not written; see the logs in {preparo}")
    if eh_windows():
        rocm_sdk_ver = rocm.versao_de(f.sdk) or anonimizar(str(f.sdk))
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
    linhas += [f"argv_{nome}\t{anonimizar(formatar_argv(argv))}" for nome, argv in todos_passos]
    _instalar_saidas_com_rollback(modelo["id"], preparo, destino, linhas)
    print(f"Build ready in {destino}")
    return 0
