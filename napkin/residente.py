"""Residente dos pesos no Windows: subir, conferir, registrar e encerrar o `napkin-resident.exe`.

Responsabilidades:
- ler a identidade `{PID, criacao_FILETIME}` de um processo e falar com o residente pelo pipe de controle;
- subir o residente com log em arquivo, esperar `RESIDENTE pronto`, conferir o estado vivo (sem contaminação,
  Delta-E8M0 e modo `gdn_mxfp4` pedidos) e derrubar o processo novo se a conferência falhar;
- gravar o registro da carga (`compartilhado.json`) de forma atômica, no formato que `napkin.server.motor.real` lê;
- deixar o residente de `napkin resident` em segundo plano (ou, com `--foreground`, mantê-lo até o Ctrl+C) e
  descarregá-lo pelo pipe (`napkin resident --stop`);
- terminar um processo só depois de reconferir PID e criação, para nunca matar um PID reciclado.

@package napkin
@llmdoc Só roda no Windows (usa o `TransporteWin32` do servidor). Compartilhado pela CLI (`napkin resident`) e pelo
        runner de benchmark (`benchmarks/run_benchmarks.py`), que importa daqui as funções de identidade, de controle,
        de gravação atômica e de subida. Textos para a pessoa em inglês; identificadores em português.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import os
import secrets
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .plataforma import (eh_windows, identidade_processo_posix, pid_vivo_posix, terminar_processo_posix)

TASKLIST_WIN = r"C:\Windows\System32\tasklist.exe"
"""Lista de processos do Windows, usada para saber se um PID ainda existe."""

DETACHED_PROCESS = 0x00000008
"""`creationflags` de processo sem console (o runner de benchmark deixa o residente vivo depois de sair)."""

CREATE_NEW_PROCESS_GROUP = 0x00000200
"""`creationflags` de grupo próprio: o Ctrl+C do console não chega ao residente, que é encerrado pelo pipe."""

PRAZO_PRONTO_S = 180.0 if eh_windows() else 600.0
"""Prazo para o residente carregar os pesos e imprimir `RESIDENTE pronto` (600 s no Linux/WSL2 para 9p)."""

MARCA_PRONTO = "RESIDENTE pronto "
"""Linha que o residente imprime quando os pesos estão carregados (`residente_pesos.hip`)."""

NOME_REGISTRO = "compartilhado.json"
"""Registro da carga do residente, em `dados\\residente` (o `serve --model` o lê)."""

PREFIXOS_CARGA =("bancos alocados=", "carga shards=", "RESULTADO delta_e8m0_residente ")
"""Linhas do log da carga guardadas no registro."""


def gravar_texto_atomico(destino: Path, conteudo: str) -> None:
    """Grava `conteudo` UTF-8 em `destino` de forma atômica via arquivo temporário irmão, `fsync` e `os.replace`.

    @param destino Caminho final do arquivo a gravar.
    @param conteudo Texto UTF-8 completo a persistir.
    @return None
    @throws OSError Se a criação, sincronização ou substituição falhar no sistema de arquivos.
    @llmdoc Impede truncamento parcial de `compartilhado.json` e dos relatórios do benchmark em caso de interrupção ou
            leitura concorrente por outro processo.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    arq_tmp = destino.with_name(f".{destino.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(arq_tmp, "w", encoding="utf-8", newline="\n") as arq:
            arq.write(conteudo)
            arq.flush()
            os.fsync(arq.fileno())
        os.replace(arq_tmp, destino)
    except BaseException:
        try:
            arq_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _transporte():
    """Transporte do residente adequado à plataforma (`TransporteWin32` no Windows, `TransportePOSIX` no Linux).

    @return TransporteWin32 | TransportePOSIX Instância nova.
    @llmdoc Importado sob demanda para manter leve o carregamento do módulo.
    """
    if eh_windows():
        from .server.motor.real import TransporteWin32
        return TransporteWin32()
    from .server.motor.real import TransportePOSIX
    return TransportePOSIX()


def obter_identidade_pid(pid: int) -> dict:
    """Lê o par `{PID, criacao_FILETIME}` de um processo (FILETIME no Windows; starttime de `/proc` no POSIX).

    @param pid PID do processo do residente.
    @return dict Dicionário `{"PID": int, "criacao_FILETIME": int}`.
    @llmdoc Garante identidade única do residente no `compartilhado.json` (o PID sozinho pode ser reciclado).
    """
    if not eh_windows():
        return identidade_processo_posix(pid)
    tr = _transporte()
    proc = tr._api.OpenProcess(tr.PROCESSO_CONSULTA_LIMITADA, False, pid)
    if not proc:
        tr._falhar("OpenProcess")
    try:
        p, ft = tr._identidade(proc)
        return {"PID": p, "criacao_FILETIME": ft}
    finally:
        tr._api.CloseHandle(proc)


def comando_controle_residente(controle: str, identidade: dict, payload: dict, prazo: float = 20.0) -> dict:
    """Envia um comando JSON ao pipe de controle do residente e devolve a resposta.

    @param controle Nome lógico do pipe de controle do residente.
    @param identidade Par `{PID, criacao_FILETIME}` esperado.
    @param payload Comando JSON (`{"comando": "estado"}` ou `{"comando": "encerrar"}`).
    @param prazo Timeout em segundos.
    @return dict Resposta JSON do residente.
    @llmdoc Usa o transporte nativo Win32 do servidor HTTP, que confere quem serve o pipe.
    """
    tr = _transporte()
    with tr.abrir_controle(controle, identidade, prazo) as canal:
        canal.write((json.dumps(payload) + "\n").encode("utf-8"))
        buf = bytearray()
        while True:
            b = canal.read(1)
            if not b:
                break
            buf.extend(b)
            if b == b"\n":
                break
    linha = buf.decode("utf-8", errors="replace").strip()
    return json.loads(linha) if linha else {}


def pid_listado(pid: int) -> bool:
    """Diz se um PID está ativo no sistema operacional atual.

    @param pid PID procurado.
    @return bool Verdadeiro com o processo vivo.
    @llmdoc Windows: `tasklist /FI "PID eq N"` com `stdin=DEVNULL`. Linux/POSIX: `/proc/<pid>/stat` (ignora zumbi).
    """
    if not eh_windows():
        return pid_vivo_posix(pid)
    saida = subprocess.check_output([TASKLIST_WIN, "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    return any(len(p := [c.strip('"') for c in linha.split('","')]) > 1 and p[1] == str(int(pid))
               for linha in saida.splitlines())


def terminar_pid_verificado(pid: int, filetime_esperado: int) -> None:
    """Termina um processo verificando estritamente sua identidade `(PID, criacao_FILETIME/starttime)`.

    @param pid PID do processo a encerrar.
    @param filetime_esperado Identidade temporal capturada para o mesmo processo antes da chamada.
    @return None
    @throws RuntimeError Se a identidade divergir (PID reciclado) ou o término falhar com o processo ainda vivo.
    @llmdoc Impede encerrar processo errado caso o SO tenha reciclado o PID. Processo que já saiu não é erro.
    """
    if not eh_windows():
        terminar_processo_posix(pid, filetime_esperado)
        return
    tr = _transporte()
    acesso = tr.PROCESSO_CONSULTA_LIMITADA | 0x0001
    proc = tr._api.OpenProcess(acesso, False, int(pid))
    if not proc:
        return
    try:
        p, ft = tr._identidade(proc)
        if p != int(pid) or ft != int(filetime_esperado):
            raise RuntimeError(
                f"PID+FILETIME mismatch while releasing resident: {(p, ft)} != {(int(pid), int(filetime_esperado))}"
            )
        if not tr._api.TerminateProcess(proc, 1):
            if pid_listado(int(pid)):
                tr._falhar("TerminateProcess")
    finally:
        tr._api.CloseHandle(proc)


@dataclass
class ResidenteVivo:
    """Residente recém-subido e conferido.

    @llmdoc `estado` é a resposta do comando `estado` logo depois de `RESIDENTE pronto`.
    """

    processo: subprocess.Popen
    controle: str
    identidade: dict
    estado: dict
    pronto_s: float
    log: Path


def derrubar_residente_novo(processo: subprocess.Popen, controle: str, identidade: dict | None,
                            pronto: bool = False) -> None:
    """Derruba um residente recém-criado que não passou na conferência ou foi interrompido.

    @param processo Processo do residente.
    @param controle Nome do pipe/socket de controle.
    @param identidade Identidade lida (ou None, se nem isso deu).
    @param pronto True somente quando o residente já publicou `MARCA_PRONTO` e abriu o canal de controle.
    @return None
    @llmdoc Quando `pronto=True`, envia `encerrar` cooperativamente pelo canal de controle e aguarda até 15 s pela
            saída ordenada antes de escalar para término forçado. Em `pronto=False` (ainda carregando, sem socket)
            ou diante de `KeyboardInterrupt` repetido, protege o `kill()` contra novas interrupções para garantir que
            nenhum residente órfão fique segurando VRAM.
    """
    if processo.poll() is not None:
        return
    interrompido: BaseException | None = None
    if pronto and identidade is not None:
        try:
            comando_controle_residente(controle, identidade, {"comando": "encerrar"}, prazo=3.0)
            processo.wait(timeout=15.0)
        except KeyboardInterrupt as exc:
            interrompido = exc
        except Exception:
            pass
    if processo.poll() is None:
        try:
            if identidade is not None and interrompido is None:
                terminar_pid_verificado(processo.pid, int(identidade["criacao_FILETIME"]))
            else:
                processo.kill()
        except KeyboardInterrupt as exc:
            interrompido = exc
            try:
                processo.kill()
            except Exception:
                pass
        except Exception:
            try:
                processo.kill()
            except Exception:
                pass
    try:
        processo.wait(timeout=15.0)
    except KeyboardInterrupt as exc:
        interrompido = exc
        if processo.poll() is None:
            try:
                processo.kill()
                processo.wait(timeout=5.0)
            except Exception:
                pass
    except Exception:
        pass
    for _ in range(20):
        if not pid_listado(processo.pid):
            break
        try:
            time.sleep(0.5)
        except KeyboardInterrupt as exc:
            interrompido = exc
            if processo.poll() is None:
                try:
                    processo.kill()
                except Exception:
                    pass
            break
    if interrompido is not None:
        raise interrompido


def subir_residente(argv: list[str], controle: str, ambiente: dict, log: Path, *, creationflags: int,
                    delta_esperado: bool, gdn_esperado: int | None, prazo_s: float = PRAZO_PRONTO_S) -> ResidenteVivo:
    """Sobe o residente, espera os pesos carregarem e confere o estado vivo.

    @param argv Argv completo do residente (o executável primeiro, com `controle=<controle>`).
    @param controle Nome do pipe de controle passado em `argv`.
    @param ambiente Ambiente do processo.
    @param log Arquivo do log (stdout e stderr do residente).
    @param creationflags Flags do `Popen` (`DETACHED_PROCESS`, `CREATE_NEW_PROCESS_GROUP`).
    @param delta_esperado Verdadeiro para exigir `mxfp4_delta_e8m0` ligado no estado.
    @param gdn_esperado Modo `gdn_mxfp4` exigido no estado, ou None para não conferir.
    @param prazo_s Prazo até `RESIDENTE pronto`.
    @return ResidenteVivo Processo, identidade, estado e tempo até ficar pronto.
    @throws RuntimeError Saída precoce (com a cauda do log), prazo esgotado, residente contaminado, Delta-E8M0 ou modo
            diferente do pedido. Em qualquer falha (ou Ctrl+C) o processo novo é derrubado antes de relançar.
    @llmdoc Lê o log a cada 0,5 s procurando `MARCA_PRONTO`; o estado vem do pipe de controle, com a identidade lida
            logo depois do `Popen`.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    with open(log, "wb") as arq_log:
        opcoes_popen: dict = dict(stdin=subprocess.DEVNULL, stdout=arq_log, stderr=subprocess.STDOUT,
                                  env=ambiente, close_fds=True)
        if eh_windows():
            opcoes_popen["creationflags"] = creationflags
        else:
            opcoes_popen["start_new_session"] = True
        processo = subprocess.Popen(argv, **opcoes_popen)
    identidade: dict | None = None
    pronto_visto = False
    try:
        try:
            identidade = obter_identidade_pid(processo.pid)
        except (OSError, ProcessLookupError):
            try:
                processo.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            cauda = log.read_text(encoding="utf-8", errors="replace")[-2500:]
            raise RuntimeError(f"the resident exited prematurely ({processo.returncode}):\n{cauda}") from None
        limite = time.monotonic() + prazo_s
        while time.monotonic() < limite:
            if processo.poll() is not None:
                cauda = log.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"the resident exited prematurely ({processo.returncode}):\n{cauda}")
            if MARCA_PRONTO in log.read_text(encoding="utf-8", errors="replace"):
                pronto_visto = True
                pronto_s = time.perf_counter() - inicio
                estado = comando_controle_residente(controle, identidade, {"comando": "estado"}, prazo=15.0)
                if estado.get("contaminado"):
                    raise RuntimeError(f"the resident started contaminated: {estado}")
                if delta_esperado and not bool(estado.get("mxfp4_delta_e8m0")):
                    raise RuntimeError(f"the resident started without mxfp4_delta_e8m0=true: {estado}")
                if gdn_esperado is not None and "gdn_mxfp4_modo" in estado \
                        and estado.get("gdn_mxfp4_modo") != gdn_esperado:
                    raise RuntimeError(f"the resident started with gdn_mxfp4_modo={estado.get('gdn_mxfp4_modo')}, "
                                       f"expected {gdn_esperado}")
                return ResidenteVivo(processo, controle, identidade, estado, pronto_s, log)
            time.sleep(0.5)
        raise RuntimeError(f"timed out after {prazo_s:.0f} s waiting for the resident to load the weights (log: {log})")
    except BaseException:
        derrubar_residente_novo(processo, controle, identidade, pronto=pronto_visto)
        raise


def linhas_carga(log: Path) -> list[str]:
    """Linhas do log que resumem a carga dos pesos.

    @param log Log do residente.
    @return list[str] Linhas que começam com `PREFIXOS_CARGA`.
    @llmdoc Vão para o registro (`carga_inicial`).
    """
    return [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip().startswith(PREFIXOS_CARGA)]


def opcoes_argv(argv: list[str]) -> dict[str, str]:
    """Mapa `chave -> valor` das opções `chave=valor` do argv do residente.

    @param argv Argv do residente.
    @return dict[str, str] Opções (sem o executável).
    @llmdoc Usado para montar o `contrato_carga` do registro a partir do próprio argv.
    """
    return dict(parte.split("=", 1) for parte in argv[1:] if "=" in parte)


def pastas_rocm_runtime() -> list[str]:
    """Pastas com as bibliotecas de runtime do ROCm deste ambiente (`amdhip64`, `hiprtc`).

    @return list[str] No Windows, `_rocm_sdk_core\\bin` e `_rocm_sdk_libraries\\bin`; no Linux, `$ROCM_PATH/lib`,
            `/opt/rocm/lib` e a `lib` da wheel `_rocm_sdk_core`, quando existentes.
    @throws SystemExit No Windows, sem o ROCm SDK no ambiente.
    @llmdoc O residente carrega o HIP do SDK com que foi compilado. No Linux o `rpath` do binário aponta para o ROCm de
            quem compilou; `LD_LIBRARY_PATH` com estas pastas é o que acha o HIP nos binários publicados e o
            `libhiprtc.so` no `dlopen`.
    """
    if not eh_windows():
        candidatas = [Path(c) for c in (os.environ.get("ROCM_PATH", "").strip(), "/opt/rocm") if c]
        espec = importlib.util.find_spec("_rocm_sdk_core")
        if espec is not None and espec.submodule_search_locations:
            candidatas.append(Path(list(espec.submodule_search_locations)[0]))
        return list(dict.fromkeys(str(c / "lib") for c in candidatas if (c / "lib").is_dir()))
    pastas = []
    for pacote in ("_rocm_sdk_core", "_rocm_sdk_libraries"):
        espec = importlib.util.find_spec(pacote)
        if espec is None or not espec.submodule_search_locations:
            if pacote == "_rocm_sdk_core":
                raise SystemExit("ROCm SDK not found in this environment: run installer\\install.ps1")
            continue
        bin_dir = Path(list(espec.submodule_search_locations)[0]) / "bin"
        if bin_dir.is_dir():
            pastas.append(str(bin_dir))
    if not pastas:
        raise SystemExit("ROCm SDK runtime DLLs not found in this environment: run installer\\install.ps1")
    return pastas


def residente_registrado_vivo(registro: Path) -> dict | None:
    """Lê um registro existente e diz se o residente dele ainda está vivo.

    @param registro Caminho do `compartilhado.json`.
    @return dict | None A identidade do residente vivo, ou None (sem registro, ilegível ou processo encerrado).
    @llmdoc Vivo = o PID existe e tem a mesma criação gravada (PID reciclado não conta).
    """
    try:
        dados = json.loads(registro.read_text(encoding="utf-8"))
        identidade = dados["identidade_servidor_controle"]
        return identidade if obter_identidade_pid(int(identidade["PID"])) == identidade else None
    except Exception:
        return None


def rodar_residente(argv: list[str], *, modelo: dict, pasta_dados: Path, motor_dll: str, delta_e8m0: bool,
                    gdn_mxfp4: int, primeiro_plano: bool) -> int:
    """Sobe o residente de `napkin resident`, grava o registro e o deixa em segundo plano (ou até o Ctrl+C).

    @param argv Argv do residente (de `argv_residente`), com `controle=`, `pesos=` e `contexto=`.
    @param modelo Entrada do catálogo do modelo carregado.
    @param pasta_dados Pasta `dados\\residente` (registro e logs).
    @param motor_dll DLL do motor do mesmo build (`kernels\\<id>\\napkin-engine.dll`), gravada no registro.
    @param delta_e8m0 Verdadeiro com Delta-E8M0 pedido no argv.
    @param gdn_mxfp4 Modo `gdn_mxfp4` pedido (0 no modo normal).
    @param primeiro_plano Verdadeiro com `--foreground`: a CLI fica com o residente até o Ctrl+C.
    @return int 0 com o residente pronto em segundo plano ou encerrado pelo Ctrl+C; o código do residente se ele sair
            sozinho em primeiro plano.
    @throws SystemExit Outro residente registrado ainda vivo, ROCm SDK ausente ou falha na subida (com o log).
    @llmdoc Em segundo plano (padrão) o residente nasce sem console (`DETACHED_PROCESS`) e sobrevive ao fim da CLI e
            ao fechamento da janela; quem o descarrega é `parar_residente` (`napkin resident --stop`), e um registro de
            residente morto é reconhecido por `residente_registrado_vivo`. Em primeiro plano ele roda em grupo de
            processo próprio: o Ctrl+C (e o Ctrl+Break) do console chega só a esta CLI, que manda `encerrar` pelo pipe,
            espera até 60 s e, se preciso, termina pelo HANDLE verificado, apagando o registro na saída. O Ctrl+C
            durante a carga derruba o residente novo nos dois modos (`subir_residente`).
    """
    registro = pasta_dados / NOME_REGISTRO
    vivo = residente_registrado_vivo(registro)
    if vivo is not None:
        raise SystemExit(f"a resident is already running (PID {vivo['PID']}, registry {registro}): unload it first "
                         "with 'napkin resident --stop'")
    opcoes = opcoes_argv(argv)
    controle = opcoes["controle"]
    ambiente = os.environ.copy()
    rocm_dirs = pastas_rocm_runtime()
    if eh_windows():
        ambiente["PATH"] = os.pathsep.join(rocm_dirs + [ambiente.get("PATH", "")])
    elif rocm_dirs:
        atual_ld = ambiente.get("LD_LIBRARY_PATH", "")
        ambiente["LD_LIBRARY_PATH"] = os.pathsep.join(rocm_dirs + ([atual_ld] if atual_ld else []))
    ambiente["GPU_RESOURCE_CACHE_SIZE"] = "0"
    log = pasta_dados / f"resident-{datetime.datetime.now():%Y%m%d-%H%M%S}.log"
    print(f"Loading {modelo['name']} on the GPU (log: {log}) ...", flush=True)
    try:
        flags = CREATE_NEW_PROCESS_GROUP if primeiro_plano else DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        vivo = subir_residente(argv, controle, ambiente, log, creationflags=flags,
                               delta_esperado=delta_e8m0, gdn_esperado=gdn_mxfp4)
    except RuntimeError as erro:
        raise SystemExit(f"napkin resident: {erro}") from None
    try:
        conteudo = {
            "controle": controle,
            "identidade_servidor_controle": vivo.identidade,
            "contrato_carga": {"pesos": opcoes["pesos"], "contexto": opcoes["contexto"]},
            "ambiente_diagnostico": {"GPU_RESOURCE_CACHE_SIZE": "0", "MK395_GDN_MXFP4": str(gdn_mxfp4)},
            "comando_residente": argv,
            "residente_exe": argv[0],
            "residente_exe_sha256": hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest(),
            "motor_dll": motor_dll,
            "modelo": modelo["id"],
            "estado": vivo.estado,
            "pronto_s": vivo.pronto_s,
            "carga_inicial": linhas_carga(log),
        }
        gravar_texto_atomico(registro, json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n")
    except BaseException:
        derrubar_residente_novo(vivo.processo, controle, vivo.identidade, pronto=True)
        raise
    print(f"Resident ready in {vivo.pronto_s:.1f} s (PID {vivo.identidade['PID']}). Registry: {registro}", flush=True)
    if not primeiro_plano:
        print("The weights stay on the GPU in the background. Next: napkin serve --model "
              f"{modelo['id']}   (unload with: napkin resident --stop)", flush=True)
        return 0
    print("Keep this window open; press Ctrl+C to unload the weights.", flush=True)
    return manter_ate_interromper(vivo, registro)


def parar_residente(pasta_dados: Path) -> int:
    """Descarrega o residente registrado (`napkin resident --stop`).

    @param pasta_dados Pasta `dados\\residente`.
    @return int 0 com o residente encerrado ou sem residente vivo.
    @throws SystemExit Se o residente continuar vivo depois do encerramento pelo pipe e do término verificado.
    @llmdoc Manda `encerrar` pelo pipe e espera até 60 s o PID sumir; depois termina pelo HANDLE verificado (PID e
            criação). Com o pipe indisponível (residente retido por uma troca que caiu), termina sem esperar. O
            `TerminateProcess` recusado (acesso negado a um processo que já está saindo, como depois de uma falha da
            GPU) não é erro por si: espera até 15 s o residente sumir. Registro de residente morto é só apagado.
    """
    registro = pasta_dados / NOME_REGISTRO
    vivo = residente_registrado_vivo(registro)
    if vivo is None:
        registro.unlink(missing_ok=True)
        print("No resident is running.", flush=True)
        return 0
    dados = json.loads(registro.read_text(encoding="utf-8"))
    pid = int(vivo["PID"])
    print(f"Unloading the weights (resident PID {pid}) ...", flush=True)
    prazo_saida = 60.0
    try:
        resposta = comando_controle_residente(dados["controle"], vivo, {"comando": "encerrar"}, prazo=8.0)
        print(f"Resident reply: {resposta}", flush=True)
    except Exception as erro:
        print(f"Control pipe unavailable ({erro}); terminating the verified process.", flush=True)
        prazo_saida = 0.0
    limite = time.monotonic() + prazo_saida
    while pid_listado(pid) and time.monotonic() < limite:
        time.sleep(0.5)
    if pid_listado(pid):
        try:
            terminar_pid_verificado(pid, int(vivo["criacao_FILETIME"]))
        except OSError as erro:
            print(f"TerminateProcess refused ({erro}); waiting for the resident to exit.", flush=True)
        limite = time.monotonic() + 15.0
        while residente_registrado_vivo(registro) is not None and time.monotonic() < limite:
            time.sleep(0.5)
        if residente_registrado_vivo(registro) is not None:
            raise SystemExit(f"the resident (PID {pid}) is still running after the stop")
    registro.unlink(missing_ok=True)
    print("Resident stopped.", flush=True)
    return 0


def manter_ate_interromper(vivo: ResidenteVivo, registro: Path) -> int:
    """Espera o residente sair ou o Ctrl+C, encerrando pelo pipe no segundo caso.

    @param vivo Residente subido.
    @param registro Registro a apagar na saída.
    @return int 0 no encerramento pedido; o código do residente se ele sair sozinho.
    @llmdoc Ctrl+C e Ctrl+Break viram KeyboardInterrupt (o Ctrl+Break é o que chega a um console sem foco ou a um
            grupo de processo, como num teste automatizado).
    """
    def interromper(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interromper)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interromper)
    try:
        while True:
            try:
                codigo = vivo.processo.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                continue
            cauda = vivo.log.read_text(encoding="utf-8", errors="replace")[-2500:]
            print(f"napkin resident: the resident exited on its own ({codigo}):\n{cauda}", flush=True)
            return codigo
    except KeyboardInterrupt:
        print("Unloading the weights ...", flush=True)
        try:
            resposta = comando_controle_residente(vivo.controle, vivo.identidade, {"comando": "encerrar"}, prazo=8.0)
            print(f"Resident reply: {resposta}", flush=True)
        except Exception as erro:
            print(f"Control pipe unavailable ({erro}); terminating the verified process.", flush=True)
        try:
            vivo.processo.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            terminar_pid_verificado(vivo.processo.pid, int(vivo.identidade["criacao_FILETIME"]))
            vivo.processo.wait(timeout=15.0)
        print("Resident stopped.", flush=True)
        return 0
    finally:
        registro.unlink(missing_ok=True)
