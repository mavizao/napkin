"""Primitivas portáveis de plataforma (Windows e POSIX/Linux) para CLI, residente e servidor do NAPKIN.

Responsabilidades:
- resolver nomes públicos dos artefatos de build por SO (`napkin-engine.dll`/`libnapkin-engine.so` e
  `napkin-resident.exe`/`napkin-resident`, sem módulo HSACO externo);
- gerenciar o diretório de runtime POSIX (`$XDG_RUNTIME_DIR/napkin` ou `/tmp/napkin-<uid>`, modo `0700`) e traduzir
  nomes lógicos de canal de controle para `\\\\.\\pipe\\<nome>` (Windows) ou `<runtime>/<nome>.sock` (POSIX);
- consultar e encerrar processos POSIX com verificação estrita de identidade `(PID, starttime)` via `/proc/<pid>/stat`
  (equivalente ao par `(PID, criacao_FILETIME)` do Windows, evitando atingir PID reciclado);
- consultar memória física livre e total do host (`GlobalMemoryStatusEx` no Windows, `/proc/meminfo` no Linux);
- normalizar caminhos relativos/de argumento vindos dos moldes `models/engines/*.json` para o separador do SO atual.

@package napkin.plataforma
@llmdoc Módulo sem dependências pesadas (só biblioteca padrão), compartilhado entre `cli.py`, `pacote.py`, `residente.py`,
        `troca.py`, `build.py` e `server/motor/real.py`. No Linux, `identidade_processo_posix` mantém o mesmo par de
        chaves JSON `{"PID": int, "criacao_FILETIME": int}` (preenchendo o segundo campo com `starttime` em ticks de
        `/proc/<pid>/stat`) para preservar o contrato de `compartilhado.json` e dos testes existentes.
"""

from __future__ import annotations

import os
import signal
import stat
import time
from pathlib import Path

GIB = 1 << 30
"""1 GiB em bytes."""


def eh_windows() -> bool:
    """Indica se o processo roda em Windows nativo.

    @return bool Verdadeiro em `os.name == "nt"`.
    """
    return os.name == "nt"


def nomes_artefatos_build() -> tuple[str, str]:
    """Devolve `(biblioteca_motor, executavel_residente)` para o sistema operacional atual.

    @return tuple[str, str] Nomes públicos em `kernels/<id>`.
    @llmdoc Windows: `napkin-engine.dll`, `napkin-resident.exe`.
            Linux/POSIX: `libnapkin-engine.so`, `napkin-resident`.
            NAPKIN executa 100% pelos executores nativos na biblioteca compartilhada (sem `napkin.hsaco`).
    """
    if eh_windows():
        return ("napkin-engine.dll", "napkin-resident.exe")
    return ("libnapkin-engine.so", "napkin-resident")


def _garantir_diretorio_seguro_posix(pasta: Path) -> None:
    """Garante que `pasta` é um diretório real (não symlink) pertencente ao `euid` atual, com modo `0700`.

    @param pasta Caminho do diretório alvo.
    @return None
    @throws OSError Se houver symlink, dono diferente do `euid` atual ou falha de `mkdir`/`chmod`.
    @llmdoc Equivalente exato a `garantir_diretorio_seguro_posix` em `kernels/host_win/troca_posix.h`.
    """
    euid = os.geteuid() if hasattr(os, "geteuid") else 0
    try:
        st = os.lstat(pasta)
    except FileNotFoundError:
        try:
            os.mkdir(pasta, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(pasta)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"invalid runtime directory (symlink or non-directory): {pasta}")
    if st.st_uid != euid:
        raise PermissionError(f"runtime directory {pasta} is owned by uid {st.st_uid}, expected {euid}")
    os.chmod(pasta, 0o700)


def diretorio_runtime_posix() -> Path:
    """Garante e devolve o diretório canônico de runtime do usuário para sockets e travas POSIX.

    @return Path Diretório validado (modo `0700`, dono == `euid`, sem symlink).
    @throws OSError Se a validação, criação ou `chmod` falhar, ou se o home estiver indisponível/longo sem
            `NAPKIN_RUNTIME_DIR`.
    @llmdoc Persistente fora de `/tmp`, `/var/tmp`, `/dev/shm` e `/run/user` (imune a `systemd-tmpfiles` e
            `RemoveIPC=yes`), independente de `$HOME`/`$XDG_RUNTIME_DIR` e sem depender de `~/.cache`: usa
            `NAPKIN_RUNTIME_DIR` quando definido ou `<pw_dir>/.napkin-run` (<= 55 bytes em `os.fsencode`, idêntico
            ao `size()` em bytes do C++). Em contas de serviço sem home válido, falha alto exigindo
            `NAPKIN_RUNTIME_DIR` persistente. Mesma regra exata de `kernels/host_win/troca_posix.h`.
    """
    override = os.environ.get("NAPKIN_RUNTIME_DIR", "").strip()
    if override:
        pasta = Path(override)
        _garantir_diretorio_seguro_posix(pasta)
        return pasta
    euid = os.geteuid() if hasattr(os, "geteuid") else 0
    pw_dir = ""
    try:
        import pwd
        pw_dir = pwd.getpwuid(euid).pw_dir or ""
    except (ImportError, KeyError):
        pw_dir = ""
    if pw_dir.startswith("/"):
        base_home = Path(pw_dir)
        p_run = base_home / ".napkin-run"
        if len(os.fsencode(p_run)) <= 55:
            try:
                st_home = os.lstat(base_home)
                home_ok = (not stat.S_ISLNK(st_home.st_mode) and stat.S_ISDIR(st_home.st_mode)
                           and st_home.st_uid == euid)
            except OSError:
                home_ok = False
            if home_ok:
                _garantir_diretorio_seguro_posix(p_run)
                return p_run
    raise OSError(
        "user home directory unavailable or too long for AF_UNIX socket: "
        "set NAPKIN_RUNTIME_DIR to a persistent directory owned by your user"
    )


def caminho_canal_controle(nome: str) -> str:
    """Resolve o endereço do canal de controle do residente no SO atual.

    @param nome Nome lógico do controle (ou caminho completo de socket no POSIX).
    @return str `\\\\.\\pipe\\<nome>` no Windows; `<runtime>/<nome>.sock` (ou `nome` se absoluto) no POSIX.
    @throws ValueError Se `nome` for vazio ou contiver path traversal.
    """
    if not nome:
        raise ValueError("control channel name cannot be empty")
    if eh_windows():
        return nome if nome.startswith("\\\\.\\pipe\\") else "\\\\.\\pipe\\" + nome
    if nome.startswith("/"):
        return nome
    if "/" in nome or "\\" in nome or ".." in nome:
        raise ValueError(f"invalid POSIX control channel name: {nome!r}")
    sufixo = nome if nome.endswith(".sock") else f"{nome}.sock"
    return str(diretorio_runtime_posix() / sufixo)


def caminho_trava_posix(nome: str) -> Path:
    """Caminho do arquivo de trava `flock` POSIX para um recurso lógico (ex.: `Global\\MK395.GPU`).

    @param nome Identificador lógico do recurso.
    @return Path Arquivo dentro de `diretorio_runtime_posix()`.
    @llmdoc Converte caracteres não alfanuméricos em `_` para manter nomes planos no diretório de runtime.
    """
    seguro = "".join(c if (c.isalnum() or c in ".-_") else "_" for c in nome).strip("_") or "trava"
    return diretorio_runtime_posix() / f"lock-{seguro}.lock"


def _ler_stat_posix(pid: int, raiz_proc: str = "/proc") -> tuple[str, int]:
    """Lê estado (`R`/`S`/`Z`...) e `starttime` (campo 22) de `/proc/<pid>/stat`.

    @param pid PID do processo.
    @param raiz_proc Raiz do procfs (injetável para testes).
    @return tuple[str, int] `(estado, starttime_ticks)`.
    @throws OSError Se o processo não existir ou `/proc/<pid>/stat` estiver ilegível.
    @throws ValueError Se o formato de `/proc/<pid>/stat` for inválido.
    @llmdoc Usa `rindex(")")` para não quebrar quando o nome do executável (`comm`) contém espaços ou parênteses.
    """
    texto = Path(raiz_proc, str(int(pid)), "stat").read_text(encoding="ascii", errors="replace")
    fim_comm = texto.rindex(")")
    campos = texto[fim_comm + 2:].split()
    if len(campos) < 20:
        raise ValueError(f"/proc/{pid}/stat truncated: {len(campos)} fields after comm")
    # campos[0] = campo 3 (state); campos[19] = campo 22 (starttime)
    return campos[0], int(campos[19])


def identidade_processo_posix(pid: int, raiz_proc: str = "/proc") -> dict:
    """Lê a identidade estável `{PID, criacao_FILETIME}` de um processo POSIX via `/proc/<pid>/stat`.

    @param pid PID do processo.
    @param raiz_proc Raiz do procfs (parâmetro para testes).
    @return dict `{"PID": int, "criacao_FILETIME": int}` (starttime em ticks desde o boot).
    @throws OSError Se o processo não existir ou já estiver zumbi (`Z`/`X`).
    """
    estado, starttime = _ler_stat_posix(pid, raiz_proc=raiz_proc)
    if estado in ("Z", "X", "x"):
        raise ProcessLookupError(f"process {pid} is zombie/dead (state={estado})")
    return {"PID": int(pid), "criacao_FILETIME": int(starttime)}


def pid_vivo_posix(pid: int, raiz_proc: str = "/proc") -> bool:
    """Diz se um PID está vivo (e não zumbi) no Linux.

    @param pid PID procurado.
    @param raiz_proc Raiz do procfs.
    @return bool Verdadeiro se vivo.
    """
    try:
        estado, _ = _ler_stat_posix(pid, raiz_proc=raiz_proc)
    except (OSError, ValueError):
        return False
    return estado not in ("Z", "X", "x")


def terminar_processo_posix(pid: int, inicio_esperado: int, *, prazo_term_s: float = 5.0,
                            raiz_proc: str = "/proc") -> None:
    """Termina um processo POSIX conferindo antes sua identidade `(PID, starttime)`.

    @param pid PID do processo a encerrar.
    @param inicio_esperado `starttime` (gravado em `criacao_FILETIME`) esperado para esse PID.
    @param prazo_term_s Tempo de espera após `SIGTERM` antes de escalar para `SIGKILL`.
    @param raiz_proc Raiz do procfs.
    @return None
    @throws RuntimeError Se o PID tiver sido reciclado (`starttime` diferente).
    @throws OSError Em falha de sinalização que não seja processo já encerrado.
    @llmdoc Prefere `os.pidfd_open` + `signal.pidfd_send_signal` quando disponível no kernel/Python (elimina corrida
            de reciclagem de PID entre checagem e sinal). Processo que já saiu não é erro.
    """
    pid_int = int(pid)
    try:
        ident = identidade_processo_posix(pid_int, raiz_proc=raiz_proc)
    except (FileNotFoundError, ProcessLookupError):
        return
    if ident["criacao_FILETIME"] != int(inicio_esperado):
        raise RuntimeError(
            f"PID+starttime mismatch while releasing resident: "
            f"({ident['PID']}, {ident['criacao_FILETIME']}) != ({pid_int}, {int(inicio_esperado)})"
        )
    pidfd = None
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal") and raiz_proc == "/proc":
        try:
            pidfd = os.pidfd_open(pid_int, 0)
            # Revalida identidade já segurando o pidfd para zerar janela de corrida
            ident2 = identidade_processo_posix(pid_int, raiz_proc=raiz_proc)
            if ident2["criacao_FILETIME"] != int(inicio_esperado):
                raise RuntimeError(
                    f"PID+starttime changed while opening pidfd: {ident2['criacao_FILETIME']} != {int(inicio_esperado)}"
                )
        except (FileNotFoundError, ProcessLookupError):
            if pidfd is not None:
                os.close(pidfd)
            return
        except OSError:
            if pidfd is not None:
                os.close(pidfd)
            pidfd = None
        except BaseException:
            if pidfd is not None:
                os.close(pidfd)
            raise

    def enviar(sinal: int) -> None:
        try:
            if pidfd is not None:
                signal.pidfd_send_signal(pidfd, sinal)
            else:
                os.kill(pid_int, sinal)
        except ProcessLookupError:
            pass

    try:
        enviar(signal.SIGTERM)
        limite = time.monotonic() + max(0.0, prazo_term_s)
        while pid_vivo_posix(pid_int, raiz_proc=raiz_proc) and time.monotonic() < limite:
            time.sleep(0.1)
        if pid_vivo_posix(pid_int, raiz_proc=raiz_proc):
            if pidfd is None:
                try:
                    ident_fim = identidade_processo_posix(pid_int, raiz_proc=raiz_proc)
                except (FileNotFoundError, ProcessLookupError):
                    return
                if ident_fim["criacao_FILETIME"] != int(inicio_esperado):
                    return
            enviar(signal.SIGKILL)
    finally:
        if pidfd is not None:
            os.close(pidfd)


def _ler_meminfo_linux(caminho: Path = Path("/proc/meminfo")) -> dict[str, int]:
    """Lê campos em bytes de `/proc/meminfo`.

    @param caminho Arquivo meminfo (parâmetro para testes).
    @return dict[str, int] Mapa `chave -> bytes`.
    @throws OSError Se o arquivo estiver ilegível.
    """
    info: dict[str, int] = {}
    for linha in caminho.read_text(encoding="ascii", errors="replace").splitlines():
        chave, sep, resto = linha.partition(":")
        if not sep:
            continue
        partes = resto.split()
        if partes and partes[0].isdigit():
            fator = 1024 if len(partes) > 1 and partes[1].lower() == "kb" else 1
            info[chave.strip()] = int(partes[0]) * fator
    return info


def memoria_host_livre() -> int:
    """RAM física disponível agora (Windows `GlobalMemoryStatusEx`, Linux `/proc/meminfo` `MemAvailable`).

    @return int Bytes livres.
    @throws OSError Se a consulta falhar ou `MemAvailable` não estiver presente.
    """
    if eh_windows():
        import ctypes

        class EstadoMemoria(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        estado = EstadoMemoria()
        estado.dwLength = ctypes.sizeof(EstadoMemoria)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(estado.ullAvailPhys)
    info = _ler_meminfo_linux()
    if "MemAvailable" not in info:
        raise OSError("/proc/meminfo does not report MemAvailable")
    return info["MemAvailable"]


def memoria_host_total_gb() -> float:
    """RAM física total instalada em GiB.

    @return float Gigabytes (base 2^30).
    @throws OSError Se a consulta falhar.
    """
    if eh_windows():
        import ctypes

        class EstadoMemoria(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        estado = EstadoMemoria()
        estado.dwLength = ctypes.sizeof(EstadoMemoria)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
            raise OSError("GlobalMemoryStatusEx failed")
        return estado.ullTotalPhys / GIB
    info = _ler_meminfo_linux()
    if "MemTotal" not in info:
        raise OSError("/proc/meminfo does not report MemTotal")
    return info["MemTotal"] / GIB


def normalizar_caminho_molde(argumento: str) -> str:
    """Normaliza separadores de caminho `\\` em argumentos de moldes (`models/engines/*.json`) quando fora do Windows.

    @param argumento Elemento do `argv` do molde (ex.: `programa=/k/programs\\b1\\decode.mkg1`).
    @return str No Windows, devolve intocado; no POSIX, converte `\\` para `/` no valor de chaves de caminho.
    @llmdoc Mantém os moldes JSON 100% compatíveis com Windows sem precisar duplicá-los por SO.
    """
    if eh_windows() or "\\" not in argumento:
        return argumento
    chave, sep, valor = argumento.partition("=")
    if not sep:
        return argumento.replace("\\", "/")
    return f"{chave}={valor.replace(chr(92), '/')}"
