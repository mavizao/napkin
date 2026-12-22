"""Leitor das métricas de sistema do Windows para o servidor HTTP (Ryzen AI Max 395, gfx1151, NPU XDNA).

Responsabilidades:
- No Windows, manter UM processo persistente de `typeperf` (contadores PDH, sem processo novo por amostra) e ler a
  saída CSV linha a linha: uso da GPU (maior motor, regra do Gerenciador de Tarefas, porque o mk395_host roda nos
  motores Compute e não no 3D), memória dedicada e compartilhada do adaptador da GPU, CPU, memória disponível,
  leitura e escrita de disco e uso do motor de computação da NPU, quando existir. Os nomes dos contadores são
  traduzidos para o idioma do Windows na subida (o typeperf ignora em silêncio `\\Processor` no Windows em pt-BR).
  O processo fica num Job Object e termina junto com o servidor, mesmo quando o servidor é morto à força;
- ler temperatura e potência da GPU pela `FonteADL` do registrador instalado em
  `C:\\mk395\\build\\REGISTRADOR-RELOGIO-r1\\registrador_relogio.py` (o mesmo que o `termica_prefill.py` do T762 usa;
  ADL legado `atiadlxx.dll`, `ADL2_New_QueryPMLogData_Get`): sensor PMLog 28 (temperatura GFX, °C) e sensor 23
  (potência do ASIC, W). O painel mostra as duas só como leitura;
- entregar ao coletor do `llm_http_server`, uma vez por intervalo, só os valores medidos naquela amostra, e expor
  `fontes()` com a origem e a disponibilidade de cada métrica. Origem e motivo saem em inglês, porque o painel os
  mostra nas dicas dos cartões de hardware.

No Linux o servidor usa os leitores do próprio pacote (`llm_http_server.metrics.linux_readers`).

Os adaptadores aparecem no PDH só por LUID (que muda a cada boot). A classificação vem da topologia de motores
vista no cabeçalho do `typeperf`: a GPU AMD é o adaptador com motores `3D`, `Copy` e `Compute N` (no 395, 12 tipos);
a NPU XDNA é o adaptador cujo único tipo de motor é `Compute` (MCDM sem 3D); o adaptador que só tem motores `3D`
(sem `Copy`) é o adaptador virtual de exibição e fica de fora. Ambos os LUIDs podem ser forçados por parâmetro.

O `typeperf` expande o curinga `GPU Engine(*)` uma vez, na subida: processo que começa a usar a GPU depois disso não
entra nas colunas. Por isso o processo é renovado a cada `reexpandir_s` segundos (padrão 60), com uma lacuna curta
de amostras na troca.

Unidades: memória em GiB (2^30 bytes), disco em MB/s decimais (10^6 bytes), uso em % (soma dos motores, limitada a
100), temperatura em °C e potência em W inteiros como o ADL entrega.

@package napkin.server.metricas
@llmdoc `LeitorWindows` cumpre `llm_http_server.contract.MetricsReader`. Só leitura: typeperf (PDH) e ADL PMLog; não
        altera relógio, perfil nem driver. Parser de typeperf separado em funções puras (`interpretar_cabecalho`,
        `classificar_adaptadores`, `interpretar_linha`) testadas sobre uma amostra real gravada em `tests/dados/`.
"""

from __future__ import annotations

import csv
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

NO_WINDOWS = sys.platform == "win32"

CAMINHO_TYPEPERF = r"C:\Windows\System32\typeperf.exe"
REGISTRADOR_ADL = Path(
    os.environ.get(
        "NAPKIN_REGISTRADOR_ADL",
        str(Path(__file__).resolve().parent / "registrador_relogio.py"),
    )
)
SENSOR_TEMPERATURA_ADL = 28
SENSOR_POTENCIA_ADL = 23

CONTADORES_TYPEPERF = [
    r"\GPU Engine(*)\Utilization Percentage",
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\Processor(_Total)\% Processor Time",
    r"\Memory\Available MBytes",
    r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
    r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
]

GIB = float(1 << 30)
MB = 1e6

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000

_RE_COLUNA = re.compile(r"^\\\\[^\\]+\\([^\\(]+)(?:\((.*)\))?\\([^\\]+)$")
_RE_MOTOR = re.compile(r"^pid_(\d+)_luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+_eng_(\d+)_engtype_(.+)$")
_RE_MEMORIA = re.compile(r"^luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+$")


def traduzir_contadores(caminhos: list[str]) -> tuple[list[str], dict]:
    """Converte caminhos de contador em inglês para os nomes do idioma do Windows.

    @param caminhos caminhos em inglês (ex.: `\\Processor(_Total)\\% Processor Time`).
    @return (caminhos localizados na mesma ordem, mapa (objeto local, contador local) → (objeto, contador) em inglês).
    @throws OSError fora do Windows ou PDH sem sucesso numa chamada.
    @llmdoc O typeperf só aceita nomes no idioma do sistema (no 395 em pt-BR, `\\Processor` some em silêncio; os
            contadores da GPU não são traduzidos e passam iguais). Usa PdhAddEnglishCounterW + PdhGetCounterInfoW,
            que devolve os elementos do caminho já localizados.
    """
    import ctypes

    class Informacao(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwType", ctypes.c_uint32), ("CVersion", ctypes.c_uint32),
                    ("CStatus", ctypes.c_uint32), ("lScale", ctypes.c_int32), ("lDefaultScale", ctypes.c_int32),
                    ("dwUserData", ctypes.c_size_t), ("dwQueryUserData", ctypes.c_size_t),
                    ("szFullPath", ctypes.c_wchar_p), ("szMachineName", ctypes.c_wchar_p),
                    ("szObjectName", ctypes.c_wchar_p), ("szInstanceName", ctypes.c_wchar_p),
                    ("szParentInstance", ctypes.c_wchar_p), ("dwInstanceIndex", ctypes.c_uint32),
                    ("szCounterName", ctypes.c_wchar_p), ("szExplainText", ctypes.c_wchar_p)]

    pdh = ctypes.WinDLL("pdh.dll")
    consulta = ctypes.c_void_p()
    rc = pdh.PdhOpenQueryW(None, None, ctypes.byref(consulta))
    if rc != 0:
        raise OSError(f"PdhOpenQueryW 0x{rc & 0xffffffff:08x}")
    localizados, mapa = [], {}
    try:
        for caminho in caminhos:
            achado = re.match(r"^\\([^\\(]+)(?:\((.*)\))?\\([^\\]+)$", caminho)
            if not achado:
                raise OSError(f"invalid counter path: {caminho}")
            contador = ctypes.c_void_p()
            rc = pdh.PdhAddEnglishCounterW(consulta, caminho, None, ctypes.byref(contador))
            if rc != 0:
                raise OSError(f"PdhAddEnglishCounterW({caminho}) 0x{rc & 0xffffffff:08x}")
            tamanho = ctypes.c_uint32(0)
            pdh.PdhGetCounterInfoW(contador, False, ctypes.byref(tamanho), None)
            area = ctypes.create_string_buffer(max(tamanho.value, ctypes.sizeof(Informacao)))
            tamanho.value = len(area)
            rc = pdh.PdhGetCounterInfoW(contador, False, ctypes.byref(tamanho), area)
            if rc != 0:
                raise OSError(f"PdhGetCounterInfoW({caminho}) 0x{rc & 0xffffffff:08x}")
            info = ctypes.cast(area, ctypes.POINTER(Informacao)).contents
            objeto, contador_local = info.szObjectName, info.szCounterName
            instancia = f"({achado.group(2)})" if achado.group(2) is not None else ""
            localizados.append(f"\\{objeto}{instancia}\\{contador_local}")
            mapa[(objeto, contador_local)] = (achado.group(1), achado.group(3))
    finally:
        pdh.PdhCloseQuery(consulta)
    return localizados, mapa


def interpretar_cabecalho(campos: list[str], traducao: Optional[dict] = None) -> list[Optional[dict]]:
    """Descreve cada coluna do cabeçalho CSV do typeperf.

    @param campos campos da linha de cabeçalho, já separados pelo leitor CSV (o primeiro é `(PDH-CSV 4.0)`).
    @param traducao mapa (objeto local, contador local) → (objeto, contador) em inglês, de `traduzir_contadores`;
            None quando os nomes já estão em inglês.
    @return lista paralela às colunas de dados (sem a coluna de hora): dict com `objeto`, `instancia`, `contador`
            (em inglês) e, para motores e memória de GPU, `luid` (e `pid`, `motor`, `tipo_motor`); None para coluna
            não reconhecida.
    @llmdoc `tipo_motor` é o texto depois de `engtype_` ("3D", "Compute 0", "High Priority 3D"); `motor` é o
            índice `eng_N`, que identifica o motor físico somado entre processos.
    """
    descritores: list[Optional[dict]] = []
    for campo in campos[1:]:
        achado = _RE_COLUNA.match(campo.strip())
        if not achado:
            descritores.append(None)
            continue
        objeto, instancia, contador = achado.group(1), achado.group(2) or "", achado.group(3)
        if traducao and (objeto, contador) in traducao:
            objeto, contador = traducao[(objeto, contador)]
        descritor = {"objeto": objeto, "instancia": instancia, "contador": contador}
        if objeto == "GPU Engine":
            motor = _RE_MOTOR.match(instancia)
            if motor:
                descritor.update({"pid": int(motor.group(1)), "luid": motor.group(2).lower(),
                                  "motor": int(motor.group(3)), "tipo_motor": motor.group(4)})
        elif objeto == "GPU Adapter Memory":
            memoria = _RE_MEMORIA.match(instancia)
            if memoria:
                descritor["luid"] = memoria.group(1).lower()
        descritores.append(descritor)
    return descritores


def classificar_adaptadores(descritores: list[Optional[dict]], luid_gpu: Optional[str] = None,
                            luid_npu: Optional[str] = None) -> dict:
    """Escolhe o LUID da GPU AMD e o da NPU pela topologia de motores do cabeçalho.

    @param descritores saída de `interpretar_cabecalho`.
    @param luid_gpu LUID forçado da GPU (formato `0x00000000_0x00015145`) ou None para detectar.
    @param luid_npu LUID forçado da NPU ou None para detectar.
    @return dict com `gpu` e `npu` (LUID ou None) e `motivo_gpu`/`motivo_npu` (texto quando None).
    @llmdoc GPU = adaptador com famílias 3D, Copy e Compute (o de mais tipos de motor, se houver mais de um);
            NPU = adaptador cujo único tipo de motor é exatamente `Compute`. Ambiguidade vira None com motivo,
            nunca um palpite.
    """
    tipos: dict[str, set] = {}
    for d in descritores:
        if d and d.get("tipo_motor") and d["contador"] == "Utilization Percentage":
            tipos.setdefault(d["luid"], set()).add(d["tipo_motor"])
    resultado = {"gpu": None, "npu": None, "motivo_gpu": "", "motivo_npu": ""}
    if luid_gpu:
        resultado["gpu"] = luid_gpu.lower()
    else:
        candidatas = [l for l, t in tipos.items()
                      if {"3D", "Copy"} <= t and any(x.startswith("Compute") for x in t)]
        candidatas.sort(key=lambda l: len(tipos[l]), reverse=True)
        if not candidatas:
            resultado["motivo_gpu"] = "no adapter with 3D, Copy and Compute engines in PDH"
        elif len(candidatas) > 1 and len(tipos[candidatas[0]]) == len(tipos[candidatas[1]]):
            resultado["motivo_gpu"] = f"adapters tied as the GPU: {candidatas}"
        else:
            resultado["gpu"] = candidatas[0]
    if luid_npu:
        resultado["npu"] = luid_npu.lower()
    else:
        candidatas = [l for l, t in tipos.items() if t == {"Compute"}]
        if len(candidatas) == 1:
            resultado["npu"] = candidatas[0]
        else:
            resultado["motivo_npu"] = ("no adapter with only a Compute engine (NPU) in PDH" if not candidatas
                                       else f"more than one adapter with only Compute: {candidatas}")
    return resultado


def _numero(texto: str) -> Optional[float]:
    """Converte um valor formatado do typeperf.

    @param texto campo CSV (vazio ou espaço quando o contador não tem valor nesta amostra).
    @return float ou None quando não há valor.
    @llmdoc O typeperf grava ponto decimal independente do idioma; vírgula é aceita por segurança.
    """
    texto = texto.strip()
    if not texto:
        return None
    try:
        return float(texto.replace(",", "."))
    except ValueError:
        return None


def interpretar_linha(descritores: list[Optional[dict]], adaptadores: dict, campos: list[str]) -> dict:
    """Converte uma linha de dados do typeperf nas métricas do contrato.

    @param descritores saída de `interpretar_cabecalho` do mesmo processo.
    @param adaptadores saída de `classificar_adaptadores`.
    @param campos campos da linha de dados (o primeiro é a hora local do typeperf).
    @return dict nome → valor só com as métricas medidas nesta linha (as ausentes não aparecem).
    @throws ValueError linha com número de colunas diferente do cabeçalho.
    @llmdoc Uso da GPU pela regra do Gerenciador de Tarefas: soma cada motor físico (`eng_N`) entre os processos e
            toma o maior motor do LUID da GPU, limitado a 100. A regra "só engtype_3D" do pedido inicial não serve:
            o mk395_host usa só os motores Compute (600 linhas `nome=mk395_host motor=compute` e nenhuma `3d` nos
            logs do monitor_motores_tf.ps1 do PORTE-395), e o 3D sozinho mostraria GPU ociosa com o motor rodando.
            O 3D somado sai à parte em `gpu_uso_3d_pct` e o Compute somado em `gpu_uso_compute_pct` (fora do
            contrato, para conferência). npu_uso_pct é o maior motor do LUID da NPU. Métrica só sai se ao menos uma
            coluna dela trouxe valor. `ram_usada_gb` exige o total vindo de fora (sai daqui `ram_disponivel_gb`).
    """
    if len(campos) != len(descritores) + 1:
        raise ValueError(f"row with {len(campos)} fields for a header of {len(descritores) + 1}")
    gpu, npu = adaptadores.get("gpu"), adaptadores.get("npu")
    motores: dict[tuple[str, int], float] = {}
    familias: dict[str, float] = {}
    metricas: dict[str, float] = {}
    for descritor, texto in zip(descritores, campos[1:]):
        if descritor is None:
            continue
        valor = _numero(texto)
        if valor is None:
            continue
        objeto, contador = descritor["objeto"], descritor["contador"]
        if objeto == "GPU Engine" and "luid" in descritor:
            luid = descritor["luid"]
            if luid not in (gpu, npu):
                continue
            chave = (luid, descritor["motor"])
            motores[chave] = motores.get(chave, 0.0) + valor
            if luid == gpu and descritor["tipo_motor"] == "3D":
                familias["gpu_uso_3d_pct"] = familias.get("gpu_uso_3d_pct", 0.0) + valor
            elif luid == gpu and re.fullmatch(r"Compute \d+", descritor["tipo_motor"]):
                familias["gpu_uso_compute_pct"] = familias.get("gpu_uso_compute_pct", 0.0) + valor
        elif objeto == "GPU Adapter Memory" and gpu and descritor.get("luid") == gpu:
            if contador == "Dedicated Usage":
                metricas["gpu_mem_dedicated_gb"] = valor / GIB
            elif contador == "Shared Usage":
                metricas["gpu_mem_shared_gb"] = valor / GIB
        elif objeto == "Processor" and contador == "% Processor Time":
            metricas["cpu_pct"] = valor
        elif objeto == "Memory" and contador == "Available MBytes":
            metricas["ram_disponivel_gb"] = valor * (1 << 20) / GIB
        elif objeto == "PhysicalDisk" and contador == "Disk Read Bytes/sec":
            metricas["disk_read_mb_s"] = valor / MB
        elif objeto == "PhysicalDisk" and contador == "Disk Write Bytes/sec":
            metricas["disk_write_mb_s"] = valor / MB
    for nome, luid in (("gpu_usage_pct", gpu), ("npu_usage_pct", npu)):
        valores = [v for (l, _), v in motores.items() if luid and l == luid]
        if valores:
            metricas[nome] = min(max(valores), 100.0)
    for nome, valor in familias.items():
        metricas[nome] = min(valor, 100.0)
    return metricas


class GrupoEncerradoComServidor:
    """Job Object do Windows que encerra os processos vinculados quando o servidor termina.

    @llmdoc O servidor guarda o único handle do job, não herdável; o Windows o fecha quando o processo acaba, inclusive
            morto à força, e `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` encerra então o que estiver no job. Sem isso, o
            typeperf seguia rodando, com a pasta de trabalho do servidor presa, depois de um encerramento à força.
    """

    LIMITE_ENCERRAR_AO_FECHAR = 0x00002000
    CLASSE_LIMITES_ESTENDIDOS = 9

    def __init__(self):
        """Cria o job com o limite de encerramento.

        @return None
        @throws OSError chamada do Windows sem sucesso.
        """
        import ctypes
        from ctypes import wintypes

        class LimitesBasicos(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class LimitesEstendidos(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", LimitesBasicos), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        nucleo = ctypes.WinDLL("kernel32", use_last_error=True)
        nucleo.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        nucleo.CreateJobObjectW.restype = wintypes.HANDLE
        nucleo.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        nucleo.SetInformationJobObject.restype = wintypes.BOOL
        nucleo.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        nucleo.AssignProcessToJobObject.restype = wintypes.BOOL
        nucleo.CloseHandle.argtypes = [wintypes.HANDLE]
        self._nucleo = nucleo
        self._job = nucleo.CreateJobObjectW(None, None)
        if not self._job:
            raise ctypes.WinError(ctypes.get_last_error())
        limites = LimitesEstendidos()
        limites.BasicLimitInformation.LimitFlags = self.LIMITE_ENCERRAR_AO_FECHAR
        if not nucleo.SetInformationJobObject(self._job, self.CLASSE_LIMITES_ESTENDIDOS, ctypes.byref(limites),
                                              ctypes.sizeof(limites)):
            erro = ctypes.get_last_error()
            nucleo.CloseHandle(self._job)
            raise ctypes.WinError(erro)

    def vincular(self, processo: subprocess.Popen) -> None:
        """Põe um processo filho no job.

        @param processo processo aberto pelo servidor.
        @return None
        @throws OSError o Windows recusou o vínculo.
        """
        import ctypes

        if not self._nucleo.AssignProcessToJobObject(self._job, int(processo._handle)):
            raise ctypes.WinError(ctypes.get_last_error())


class LeitorTypeperf:
    """Processo persistente do typeperf com leitura por linha numa thread.

    @llmdoc Guarda a última amostra interpretada (`ultima()`), com o instante de chegada. Renova o processo a cada
            `reexpandir_s` para incluir instâncias de motor de processos novos. Linha que não é CSV de dados
            (mensagens do typeperf em português, linha vazia) é ignorada; linha CSV com colunas diferentes do
            cabeçalho é contada em `linhas_rejeitadas` e faz o processo ser reaberto. `diagnostico()` explica a
            falta de amostra.
    """

    def __init__(self, intervalo_s: float = 1.0, reexpandir_s: float = 60.0, luid_gpu: Optional[str] = None,
                 luid_npu: Optional[str] = None, executavel: str = CAMINHO_TYPEPERF,
                 prioridade: int = BELOW_NORMAL_PRIORITY_CLASS):
        """Prepara o leitor sem iniciar processo.

        @param intervalo_s intervalo de amostra (o typeperf aceita segundos inteiros; mínimo 1).
        @param reexpandir_s período de renovação do processo, em segundos.
        @param luid_gpu LUID forçado da GPU ou None.
        @param luid_npu LUID forçado da NPU ou None.
        @param executavel caminho do typeperf.exe.
        @param prioridade classe de prioridade do processo no Windows (padrão abaixo do normal).
        @return None
        @llmdoc Nada é executado aqui.
        """
        self.intervalo = max(1, int(round(intervalo_s)))
        self.reexpandir_s = reexpandir_s
        self.luid_gpu, self.luid_npu = luid_gpu, luid_npu
        self.executavel = executavel
        self.prioridade = prioridade
        self._trava = threading.Lock()
        self._ultima: Optional[tuple[float, dict]] = None
        self.adaptadores: dict = {"gpu": None, "npu": None, "motivo_gpu": "typeperf has no header yet",
                                  "motivo_npu": "typeperf has no header yet"}
        self.erro = ""
        self.linhas_rejeitadas = 0
        self._parar = threading.Event()
        self._processo: Optional[subprocess.Popen] = None
        self._grupo: Optional[GrupoEncerradoComServidor] = None
        self._thread: Optional[threading.Thread] = None

    def iniciar(self) -> None:
        """Inicia a thread que mantém o processo do typeperf.

        @return None
        @llmdoc Thread daemon; idempotente.
        """
        if self._thread and self._thread.is_alive():
            return
        self._parar.clear()
        self._thread = threading.Thread(target=self._laco, name="typeperf-mk395", daemon=True)
        self._thread.start()

    def parar(self) -> None:
        """Encerra o processo e a thread.

        @return None
        @llmdoc Mata o processo corrente para desbloquear a leitura e espera a thread.
        """
        self._parar.set()
        self._matar()
        if self._thread:
            self._thread.join(timeout=5)

    def ultima(self) -> Optional[tuple[float, dict]]:
        """Devolve a última amostra interpretada.

        @return tupla (instante unix de chegada, métricas) ou None.
        @llmdoc Leitura sob trava.
        """
        with self._trava:
            return self._ultima

    def diagnostico(self, agora: float) -> str:
        """Explica por que não há amostra recente do typeperf.

        @param agora instante Unix de referência.
        @return texto curto: o erro guardado; senão, quantas linhas de dados chegaram com colunas diferentes do
                cabeçalho; senão, a idade da última amostra (ou que nenhuma chegou ainda).
        @llmdoc Usado como `motivo` de `LeitorWindows.sources()`; antes o motivo era sempre "typeperf sem amostra
                recente", sem dizer se o processo morria, se as linhas eram rejeitadas ou se chegavam atrasadas.
        """
        if self.erro:
            return self.erro
        ultima = self.ultima()
        if ultima is None:
            if self.linhas_rejeitadas:
                return (f"typeperf has no accepted data line: {self.linhas_rejeitadas} with columns different from "
                        "the header")
            return "typeperf has no data line yet"
        return f"last typeperf sample {agora - ultima[0]:.0f} s ago"

    def _matar(self) -> None:
        """Termina o processo corrente, se houver.

        @return None
        @llmdoc kill direto: o typeperf não guarda estado.
        """
        processo = self._processo
        if processo and processo.poll() is None:
            processo.kill()
            try:
                processo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def _abrir(self) -> subprocess.Popen:
        """Abre um processo novo do typeperf.

        @return Popen com stdout binário.
        @throws OSError typeperf ausente, ou job do Windows não criado ou recusado (o processo aberto é encerrado).
        @llmdoc Sem janela e com a prioridade configurada; amostras infinitas (`-si` sem `-sc`). No Windows, o processo
                entra no `GrupoEncerradoComServidor`, criado na primeira abertura e mantido até o servidor terminar.
        """
        argumentos = [self.executavel, *self.contadores, "-si", str(self.intervalo)]
        if not NO_WINDOWS:
            return subprocess.Popen(argumentos, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL)
        if self._grupo is None:
            self._grupo = GrupoEncerradoComServidor()
        processo = subprocess.Popen(argumentos, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, creationflags=self.prioridade | CREATE_NO_WINDOW)
        try:
            self._grupo.vincular(processo)
        except OSError:
            processo.kill()
            processo.stdout.close()
            processo.wait()
            raise
        return processo

    def _laco(self) -> None:
        """Traduz os contadores, mantém o processo vivo, renova-o no período e interpreta as linhas.

        @return None
        @llmdoc Falha da tradução ou ao abrir é guardada em `erro` e repetida após 5 s; o cabeçalho de cada
                processo novo refaz a classificação dos adaptadores. Saída decodificada na página OEM do console
                (`oem` no Windows; é nela que o typeperf escreve, também em pipe). O processo que termina sem ter
                sido renovado nem parado é falha, com qualquer código (o kill do Windows também devolve 1, que antes
                era tomado por renovação): o motivo vai para `erro` e a reabertura espera 5 s, em vez de reabrir em
                laço sem deixar rastro. `erro` só é limpo quando uma linha de dados é aceita.
                O typeperf às vezes sobe com uma coluna a menos no cabeçalho do que nas linhas (visto no 395 com a da
                CPU, com processos nascendo na partida) e fica assim até morrer: a primeira linha com colunas
                diferentes encerra o processo e outro é aberto na hora. Se o seguinte repetir, vira `erro` e a
                reabertura só espera o que faltar para 2 s desde a anterior (o typeperf real leva cerca de 3 s até a
                primeira linha, então não espera).
        """
        codificacao = "oem" if NO_WINDOWS else "cp850"
        self.contadores, self.traducao = list(CONTADORES_TYPEPERF), None
        descasados = 0  # processos seguidos com linha de colunas diferentes do cabeçalho
        while not self._parar.is_set():
            try:
                if NO_WINDOWS and self.traducao is None:
                    self.contadores, self.traducao = traduzir_contadores(CONTADORES_TYPEPERF)
                self._processo = self._abrir()
            except OSError as erro:
                self.erro = f"typeperf did not start (PDH translation or process): {erro}"
                self._parar.wait(5)
                continue
            inicio = time.monotonic()
            descritores: Optional[list] = None
            aceitas = 0
            renovar = descasou = False
            for bruto in self._processo.stdout:
                if self._parar.is_set():
                    break
                linha = bruto.decode(codificacao, "replace").strip()
                if not linha.startswith('"'):
                    continue
                campos = next(csv.reader([linha]))
                if campos and campos[0].startswith("(PDH-CSV"):
                    descritores = interpretar_cabecalho(campos, self.traducao)
                    adaptadores = classificar_adaptadores(descritores, self.luid_gpu, self.luid_npu)
                    with self._trava:
                        self.adaptadores = adaptadores
                    continue
                if descritores is None or len(campos) != len(descritores) + 1:
                    self.linhas_rejeitadas += 1
                    descasados += 1
                    descasou = True
                    break
                metricas = interpretar_linha(descritores, self.adaptadores, campos)
                aceitas += 1
                descasados = 0
                with self._trava:
                    self._ultima = (time.time(), metricas)
                self.erro = ""
                if time.monotonic() - inicio >= self.reexpandir_s:
                    renovar = True
                    break
            self._matar()
            self._processo.stdout.close()
            if self._parar.is_set() or renovar or (descasou and descasados == 1):
                continue
            # O processo terminou sem ser renovado nem parado: o kill do Windows também dá código 1, então só
            # chegar aqui já é falha, qualquer que seja o código.
            motivo = ("typeperf reopened and its data lines still do not match the header" if descasou else
                      f"typeperf exited on its own (code {self._processo.returncode})")
            self.erro = (f"{motivo} after {aceitas} accepted data line(s); {self.linhas_rejeitadas} rejected for "
                         "columns different from the header since start")
            self._parar.wait(max(0.0, 2 - (time.monotonic() - inicio)) if descasou else 5)


class TermometroADL:
    """Temperatura e potência da GPU pelo registrador ADL instalado.

    @llmdoc Importa o registrador instalado (o mesmo arquivo que o `termica_prefill.py` usa) e
            abre a `FonteADL` dele; lê o sensor 28 (temperatura GFX, °C) e o 23 (potência do ASIC, W). Não copia
            o código do registrador nem muda perfil.
    """

    def __init__(self, registrador: Path = REGISTRADOR_ADL):
        """Carrega o registrador e abre o ADL.

        @param registrador caminho do registrador_relogio.py instalado no Windows.
        @return None
        @throws OSError registrador ou DLL ausentes; RuntimeError ADL sem PMLog ou sem os sensores 23 e 28.
        @llmdoc Mesma carga por importlib do `termica_prefill.py` (`registrador_termico_original`).
        """
        caminho = Path(registrador).resolve(strict=True)
        especificacao = importlib.util.spec_from_file_location("registrador_termico_original", caminho)
        if especificacao is None or especificacao.loader is None:
            raise RuntimeError("ADL recorder without a loader")
        modulo = importlib.util.module_from_spec(especificacao)
        especificacao.loader.exec_module(modulo)
        self.fonte = modulo.FonteADL()
        if not {SENSOR_TEMPERATURA_ADL, SENSOR_POTENCIA_ADL}.issubset(self.fonte.indices):
            self.fonte.encerrar()
            raise RuntimeError("ADL without sensors 23 (power) and 28 (GFX temperature)")
        self.descricao = (f"ADL PMLog (atiadlxx.dll) through FonteADL from {caminho}, adapter {self.fonte.adaptador}, "
                          f"sensor {{}}")

    def amostrar(self) -> dict:
        """Lê temperatura e potência.

        @return dict com `gpu_temp_c` e `potencia_w`, só os que vieram nesta leitura.
        @llmdoc Sensor vazio na leitura (não suportado ou código de erro) fica fora, sem zero inventado.
        """
        valores = self.fonte.amostrar()
        sensores = dict(zip(self.fonte.indices, valores))
        resultado = {}
        if sensores.get(SENSOR_TEMPERATURA_ADL, "") != "":
            resultado["gpu_temp_c"] = float(sensores[SENSOR_TEMPERATURA_ADL])
        if sensores.get(SENSOR_POTENCIA_ADL, "") != "":
            resultado["power_w"] = float(sensores[SENSOR_POTENCIA_ADL])
        return resultado

    def encerrar(self) -> None:
        """Fecha o contexto ADL.

        @return None
        @llmdoc Chamado uma vez no `parar()` do coletor.
        """
        self.fonte.encerrar()


def ram_total_windows_gb() -> float:
    """Memória física total pelo GlobalMemoryStatusEx.

    @return GiB.
    @throws OSError chamada sem sucesso.
    @llmdoc Lida uma vez na subida; no 395 a memória é unificada (a GPU usa parte dela como compartilhada).
    """
    import ctypes

    class Estado(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]

    estado = Estado()
    estado.dwLength = ctypes.sizeof(Estado)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
        raise OSError("GlobalMemoryStatusEx failed")
    return estado.ullTotalPhys / GIB


class LeitorWindows:
    """Leitor do contrato (`llm_http_server.contract.MetricsReader`) para o Windows: typeperf, ADL e memória total.

    @llmdoc O coletor do pacote o consulta uma vez por intervalo e publica o que ele mediu. Amostra do typeperf mais
            velha que 3 intervalos não é devolvida (o valor some do painel em vez de congelar). Fonte que falha na
            subida fica em `fontes()` como ausente, com o motivo, e as demais seguem.
    """

    def __init__(self, intervalo_s: float = 1.0, reexpandir_s: float = 60.0, luid_gpu: Optional[str] = None,
                 luid_npu: Optional[str] = None, registrador_adl: Path = REGISTRADOR_ADL,
                 relogio: Callable[[], float] = time.time):
        """Configura o leitor sem abrir nada.

        @param intervalo_s intervalo das amostras do typeperf, em segundos.
        @param reexpandir_s período de renovação do typeperf.
        @param luid_gpu LUID forçado da GPU ou None para detectar.
        @param luid_npu LUID forçado da NPU ou None para detectar.
        @param registrador_adl caminho do registrador ADL (temperatura e potência da GPU).
        @param relogio função de tempo unix (parâmetro para teste).
        """
        self.intervalo_s = intervalo_s
        self.registrador_adl = registrador_adl
        self.relogio = relogio
        self._typeperf = LeitorTypeperf(intervalo_s, reexpandir_s, luid_gpu, luid_npu)
        self._termometro: Optional[TermometroADL] = None
        self._erro_adl = ""
        self._descricao_adl = ""
        self._ram_total: Optional[float] = None
        self._erro_ram_total = ""
        self._ultimos: dict[str, float] = {}

    def start(self) -> None:
        """Abre o typeperf, o ADL e lê a memória total."""
        self._typeperf.iniciar()
        try:
            self._termometro = TermometroADL(self.registrador_adl)
            self._descricao_adl = self._termometro.descricao
        except (OSError, RuntimeError, AttributeError) as erro:
            self._erro_adl = f"ADL unavailable: {erro}"
        try:
            self._ram_total = ram_total_windows_gb()
        except OSError as erro:
            self._erro_ram_total = str(erro)

    def stop(self) -> None:
        """Encerra o typeperf e fecha o ADL."""
        self._typeperf.parar()
        if self._termometro:
            self._termometro.encerrar()
            self._termometro = None

    def sample(self) -> dict[str, float]:
        """Junta a última amostra do typeperf, a memória e os sensores do ADL.

        @return dict nome → valor só com as métricas medidas agora.
        @llmdoc `ram_usada_gb` = total − disponível do PDH.
        """
        metricas: dict[str, float] = {}
        ultima = self._typeperf.ultima()
        if ultima and self.relogio() - ultima[0] <= 3 * max(1.0, self.intervalo_s):
            metricas.update(ultima[1])
        disponivel = metricas.pop("ram_disponivel_gb", None)
        if self._ram_total is not None:
            metricas["ram_total_gb"] = self._ram_total
            if disponivel is not None:
                metricas["ram_used_gb"] = self._ram_total - disponivel
        if self._termometro:
            try:
                metricas.update(self._termometro.amostrar())
            except OSError as erro:
                self._erro_adl = f"ADL read failed: {erro}"
        self._ultimos = metricas
        return dict(metricas)

    def sources(self) -> dict:
        """Diz de onde vem cada métrica e se ela está disponível agora.

        @return dict nome → {"fonte": str, "disponivel": bool, "motivo": str}.
        @llmdoc `disponivel` reflete a última publicação; `motivo` explica a ausência (fora do Windows, sensor ou
                adaptador não encontrado, ou o `diagnostico` do typeperf: erro, linhas rejeitadas ou idade da última
                amostra).
        """
        ultimos = self._ultimos
        adaptadores = self._typeperf.adaptadores
        erro_tp = self._typeperf.diagnostico(self.relogio())
        gpu, npu = adaptadores.get("gpu"), adaptadores.get("npu")
        tp = "persistent typeperf (PDH)"
        origem = {
            "gpu_usage_pct": (f"{tp} \\GPU Engine(*)\\Utilization Percentage on LUID {gpu}: each engine summed across "
                            "processes, busiest engine (Task Manager rule; mk395_host uses Compute)",
                            adaptadores.get("motivo_gpu", "")),
            "gpu_mem_dedicated_gb": (f"{tp} \\GPU Adapter Memory(LUID {gpu})\\Dedicated Usage",
                                    adaptadores.get("motivo_gpu", "")),
            "gpu_mem_shared_gb": (f"{tp} \\GPU Adapter Memory(LUID {gpu})\\Shared Usage",
                                         adaptadores.get("motivo_gpu", "")),
            "npu_usage_pct": (f"{tp} \\GPU Engine(*engtype_Compute)\\Utilization Percentage on LUID {npu} (NPU), "
                            "busiest engine summed across processes",
                            adaptadores.get("motivo_npu", "")),
            "cpu_pct": (f"{tp} \\Processor(_Total)\\% Processor Time", ""),
            "ram_used_gb": (f"GlobalMemoryStatusEx total − {tp} \\Memory\\Available MBytes", self._erro_ram_total),
            "ram_total_gb": ("GlobalMemoryStatusEx ullTotalPhys", self._erro_ram_total),
            "disk_read_mb_s": (f"{tp} \\PhysicalDisk(_Total)\\Disk Read Bytes/sec", ""),
            "disk_write_mb_s": (f"{tp} \\PhysicalDisk(_Total)\\Disk Write Bytes/sec", ""),
        }
        if self._descricao_adl:
            origem["gpu_temp_c"] = (self._descricao_adl.format(SENSOR_TEMPERATURA_ADL), self._erro_adl)
            origem["power_w"] = (self._descricao_adl.format(SENSOR_POTENCIA_ADL), self._erro_adl)
        else:
            origem["gpu_temp_c"] = (f"ADL PMLog sensor {SENSOR_TEMPERATURA_ADL} (GFX temperature)", self._erro_adl)
            origem["power_w"] = (f"ADL PMLog sensor {SENSOR_POTENCIA_ADL} (ASIC power)", self._erro_adl)
        resultado = {}
        for nome, (fonte, motivo) in origem.items():
            disponivel = nome in ultimos
            resultado[nome] = {"source": fonte, "available": disponivel,
                               "reason": "" if disponivel else (motivo or erro_tp)}
        return resultado
