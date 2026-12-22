"""O que os binários Linux publicados exigem da máquina, e se esta máquina atende.

Responsabilidades:
- ler dos próprios binários a menor glibc e libstdc++ e a versão da biblioteca HIP que eles pedem (quem publica);
- dizer, antes do download, o que falta nesta máquina para esses binários rodarem (o `napkin pull`);
- provar, depois do download, que a biblioteca do motor carrega de verdade;
- avaliar a versão do ROCm instalada, inclusive a que trava no WSL2 (`napkin doctor` e `napkin pull`).

@package napkin.requisitos_linux
@llmdoc Só faz sentido no Linux; no Windows as DLLs vêm do ROCm SDK do `.venv`. As versões são lidas por busca nos bytes
        do ELF (`GLIBC_2.38`, `GLIBCXX_3.4.32`, `libamdhip64.so.7`), sem depender de `readelf`/`objdump`.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

ROCM_RECOMENDADO = "10.3"
"""Série do ROCm com que os binários Linux são compilados e testados."""

INSTALAR_ROCM = ("install the amdrocm-core-sdk10.3-gfx1151 package in /opt/rocm, or run "
                 "./installer/install.sh --install-rocm-wheel")
"""Como instalar o ROCm recomendado, em inglês, para as mensagens."""


def _maior_versao(conteudo: bytes, prefixo: bytes) -> tuple[int, ...] | None:
    """Maior versão `<prefixo>N.N[.N]` presente nos bytes.

    @param conteudo Bytes de um ELF.
    @param prefixo Prefixo da versão de símbolo (`b"GLIBC_"`, `b"GLIBCXX_"`).
    @return tuple[int, ...] | None A maior, ou None sem nenhuma.
    """
    achadas = re.findall(rb"(?<![A-Za-z_])" + prefixo + rb"(\d+(?:\.\d+)+)\x00", conteudo)
    return max((tuple(int(n) for n in v.split(b".")) for v in achadas), default=None)


def _texto(versao: tuple[int, ...]) -> str:
    """Versão em texto (`2.38`)."""
    return ".".join(str(n) for n in versao)


def ler_requisitos(binarios: list[Path]) -> dict[str, str]:
    """Lê o que os binários exigem, para a seção `requisitos` do release.

    @param binarios Biblioteca do motor e executável do residente.
    @return dict[str, str] `{"glibc", "glibcxx", "hip"}`, a maior exigência entre os arquivos.
    @throws SystemExit Se algum dado não for encontrado (arquivo que não é o ELF esperado).
    """
    conteudos = [caminho.read_bytes() for caminho in binarios]
    saida = {}
    for chave, prefixo in (("glibc", b"GLIBC_"), ("glibcxx", b"GLIBCXX_")):
        versoes = [v for c in conteudos if (v := _maior_versao(c, prefixo)) is not None]
        if not versoes:
            raise SystemExit(f"cannot read the {chave} requirement of {', '.join(str(b) for b in binarios)}")
        saida[chave] = _texto(max(versoes))
    hip = {m.decode() for c in conteudos for m in re.findall(rb"libamdhip64\.so\.\d+", c)}
    if len(hip) != 1:
        raise SystemExit(f"cannot read the HIP library of {', '.join(str(b) for b in binarios)} (found {sorted(hip)})")
    saida["hip"] = hip.pop()
    return saida


def _glibc_da_maquina() -> tuple[int, ...] | None:
    """Versão da glibc em uso, ou None fora da glibc (musl)."""
    try:
        nome, _, versao = os.confstr("CS_GNU_LIBC_VERSION").partition(" ")
    except (AttributeError, OSError, ValueError):
        return None
    return tuple(int(n) for n in versao.split(".")) if nome == "glibc" else None


def _glibcxx_da_maquina() -> tuple[int, ...] | None:
    """Maior `GLIBCXX_*` da libstdc++ do sistema, ou None sem ela."""
    try:
        ctypes.CDLL("libstdc++.so.6")
        mapas = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    caminho = next((linha.split()[-1] for linha in mapas.splitlines() if "libstdc++.so" in linha), None)
    return _maior_versao(Path(caminho).read_bytes(), b"GLIBCXX_") if caminho else None


def pasta_hip(soname: str = "libamdhip64.so.7") -> Path | None:
    """Pasta do ROCm em uso que tem a biblioteca HIP.

    @param soname Nome da biblioteca.
    @return Path | None Pasta `lib`, ou None sem ROCm ou com outra versão da biblioteca.
    """
    from .residente import pastas_rocm_runtime
    return next((Path(p) for p in pastas_rocm_runtime() if (Path(p) / soname).exists()), None)


def impedimentos(requisitos: dict[str, str]) -> list[str]:
    """O que impede os binários publicados de rodar nesta máquina, mesmo com o ROCm instalado.

    @param requisitos Seção `requisitos` do release (`{}` = pacote sem ela; nada a conferir antes da carga).
    @return list[str] Um motivo em inglês por exigência não atendida.
    @llmdoc ROCm ausente não entra aqui: instala-se depois, sem baixar de novo. Entra o ROCm presente com outra versão
            da biblioteca HIP, porque aí só um build local resolve.
    """
    from .residente import pastas_rocm_runtime
    motivos = []
    for chave, nome, atual in (("glibc", "glibc", _glibc_da_maquina), ("glibcxx", "libstdc++ GLIBCXX", _glibcxx_da_maquina)):
        if chave in requisitos:
            exigida, tem = tuple(int(n) for n in requisitos[chave].split(".")), atual()
            if tem is None or tem < exigida:
                motivos.append(f"they need {nome} {requisitos[chave]} or newer and this system has "
                               f"{_texto(tem) if tem else 'none'}")
    if "hip" in requisitos and pastas_rocm_runtime() and pasta_hip(requisitos["hip"]) is None:
        motivos.append(f"they need {requisitos['hip']} and the ROCm in {pastas_rocm_runtime()[0]} does not have it")
    return motivos


def erro_de_carga(biblioteca: Path) -> str | None:
    """Carrega a biblioteca do motor num processo à parte e devolve o erro do carregador, se houver.

    @param biblioteca `libnapkin-engine.so` já extraída.
    @return str | None Mensagem do carregador do sistema, ou None se carregou.
    @llmdoc Pega o que a lista de requisitos não prevê (por exemplo, falta da `libcrypto.so.3`). Não abre a GPU: só
            resolve as bibliotecas e os símbolos. A `libhiprtc` entra antes com RTLD_GLOBAL, como no residente
            (`residente_pesos.hip`): a biblioteca do motor usa os símbolos dela sem declará-la como dependência.
    """
    from .residente import pastas_rocm_runtime
    ambiente = os.environ.copy()
    ambiente["LD_LIBRARY_PATH"] = os.pathsep.join(
        [*pastas_rocm_runtime(), *filter(None, [ambiente.get("LD_LIBRARY_PATH")])])
    programa = ("import ctypes, os, sys; ctypes.CDLL('libhiprtc.so.7', os.RTLD_NOW | os.RTLD_GLOBAL); "
                "ctypes.CDLL(sys.argv[1], os.RTLD_NOW); os._exit(0)")
    saida = subprocess.run([sys.executable, "-c", programa, str(biblioteca)], capture_output=True, text=True,
                           env=ambiente, timeout=120, check=False)
    if saida.returncode == 0:
        return None
    return (saida.stderr.strip().splitlines() or [f"exit code {saida.returncode}"])[-1]


def situacao_rocm() -> tuple[str, str, str]:
    """Avalia o ROCm desta máquina para rodar o motor.

    @return tuple[str, str, str] `(estado, mensagem, correcao)`, com estado `ok`, `warn` ou `fail`.
    @llmdoc O ROCm 10.2 trava no WSL2 quando vários kernels entram na fila (ROCm/TheRock#10097): falha. Outra série
            diferente de ROCM_RECOMENDADO é só aviso. A versão vem de `<raiz>/.info/version`.
    """
    pasta = pasta_hip()
    if pasta is None:
        return "fail", "ROCm not found", f"Install ROCm {ROCM_RECOMENDADO}: {INSTALAR_ROCM}. For another folder, set ROCM_PATH."
    raiz = pasta.resolve().parent
    arquivo = raiz / ".info" / "version"
    versao = arquivo.read_text(encoding="utf-8").strip().split("-")[0] if arquivo.is_file() else ""
    descricao = f"ROCm {versao or '(unknown version)'} in {raiz}"
    if versao.startswith("10.2.") and Path("/dev/dxg").exists():
        return "fail", descricao, (f"ROCm 10.2 hangs on WSL2 (ROCm/TheRock#10097). Use ROCm {ROCM_RECOMENDADO}: "
                                   f"{INSTALAR_ROCM}.")
    if not versao.startswith(ROCM_RECOMENDADO + "."):
        return "warn", descricao, f"NAPKIN on Linux is tested with ROCm {ROCM_RECOMENDADO}: {INSTALAR_ROCM}."
    return "ok", descricao, ""
