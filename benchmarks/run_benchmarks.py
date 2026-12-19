"""Official NAPKIN performance benchmark suite (Normal INT8 & Fast MXFP4) for AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2).

Responsabilidades:
- executar as 6 cargas oficiais em inglês (`Prose`, `Repetitive prose`, `Code creation`,
  `Repetitive code creation`, `Code edit`, `Repetitive code edit`) nos lotes `B=1`, `B=2` e `B=4`
  e nos contextos `0`, `4096`, `8192` e `32768` tokens (ou maiores), tanto no **modo Normal (`INT8` GDN/QSA/MTP)**
  quanto no **modo `--fast` (`MK395_GDN_MXFP4=6`)**;
- suportar varredura configurável de **regime de cache Radix** (`--cache-modes cold`, `warm` ou `cold,warm`, além de
  `--warm-radix`) em decodificação determinística greedy (`--temperature 0.0`, recusando temperaturas `> 0.0` porque a
  DLL nativa `serve_lote` decodifica por `argmax`), sem raciocínio (`enable_thinking = False`);
- calibrar cada prompt de `>= 4096` tokens ao número exato de tokens do tokenizador real usando passagens contínuas
  desembrulhadas do corpus científico em inglês de Domínio Público (`benchmarks/corpus/public_domain_scientific_prose.txt`:
  Einstein 1920, Tesla 1892, Faraday 1861 e Darwin 1859 — `244.734` palavras humanas reais, zero SQL/ACID/B-Tree e zero
  Java 21, com deslocamento distinto por vaga/célula em modo `cold` e passagem comum em modo `warm`);
- garantir janela de saída ampliada em `B=2` e `B=4` @ `>= 32768` (`640` e `896` tokens por padrão) para sustentar
  sobreposição estacionária real de decode entre todas as vagas simultâneas;
- medir `min`, `avg` e `max` `tok/s` após o início da inferência em **prefill** e **decode**, taxa de aceitação
  especulativa, reuso de blocos Radix (`warm`) e uso físico real de memória de GPU/kernel (`DXCore local usage`);
- gerenciar de forma segura a transição de `1` único `residente_pesos.exe` por vez entre os modos `fast` e `normal`,
  gravar progresso incremental em JSON a cada célula e restaurar a produção `B41439RMP26FASTR102` ao final.

@package napkin.benchmarks
@llmdoc Roda no Python 3.12 do Windows. Nunca mantém mais de um `residente_pesos.exe` simultâneo e aborta na hora se
        detectar jogo ativo ou tela bloqueada. Textos para a pessoa, opções de CLI, cargas de benchmark e relatórios
        gerados em inglês; identificadores internos e `@llmdoc` em português.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

from napkin.server.motor import criar_motor
from napkin.server.motor.bancada_windows import NOME_PEDIDO, PosseWindows
from napkin.server.motor.real import TransporteWin32

RAIZ_MK395_PADRAO = os.environ.get("NAPKIN_BENCH_ROOT", r"C:\mk395")
CONFIG_PADRAO_B1 = os.path.join(RAIZ_MK395_PADRAO, r"build\catalogo\configs\B41439RMP24FASTR102B1.json")
CONFIG_PADRAO_B2 = os.path.join(RAIZ_MK395_PADRAO, r"build\catalogo\configs\B41439RMP24FASTR102B2.json")
CONFIG_PADRAO_B4 = os.path.join(RAIZ_MK395_PADRAO, r"build\catalogo\configs\B41439RMP26FASTR102.json")
COMPARTILHADO_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"campanha\TRIAGEM-1131-RESIDENTE-r1\compartilhado.json")
RESIDENTE_EXE_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"build\NAPKIN-5e8cfae-flashnext-20261218\residente_pesos.exe")
HSACO_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"build\CAND102-p24-20261210-1601\persistente.hsaco")
PESOS_PADRAO = os.path.join(RAIZ_MK395_PADRAO, "pesos")

TASKLIST_WIN = r"C:\Windows\System32\tasklist.exe"
POWERSHELL_WIN = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
PYTHON_WIN = os.environ.get("NAPKIN_PYTHON_EXE") or sys.executable
CATALOGO_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"build\catalogo\producoes.json")
BANCO_HTTP_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"campanha\SERVIDOR-HTTP-1170-20261119\metricas.sqlite")
LOG_HTTP_PADRAO = os.path.join(RAIZ_MK395_PADRAO, r"campanha\SERVIDOR-HTTP-1170-20261119\http-8080-restaurado.log")

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CONTEXTO_MINIMO_WARM_RADIX = 2560


@dataclass(frozen=True)
class CargaBenchmark:
    """Definição imutável de uma carga oficial da suíte em inglês.

    @llmdoc `codigo_base` fica sempre imediatamente antes de `instrucao` para permanecer na janela recente de atenção
            e do Prompt Lookup mesmo em contextos preenchidos até `32.768` tokens.
    """

    chave: str
    nome: str
    categoria: str
    descricao: str
    sistema: str
    codigo_base: str
    instrucao: str


CLASSE_JAVA_EDICAO = """```java
package com.napkin.settlement;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.Objects;

public class CustomerSettlementAccount {
    private String accountId;
    private String customerName;
    private String currencyCode;
    private String regionCode;
    private BigDecimal availableBalance;
    private BigDecimal reservedBalance;
    private BigDecimal dailyLimit;
    private long sequenceNumber;
    private boolean active;
    private Instant updatedAt;

    public CustomerSettlementAccount(
            String accountId,
            String customerName,
            String currencyCode,
            String regionCode,
            BigDecimal availableBalance,
            BigDecimal reservedBalance,
            BigDecimal dailyLimit,
            long sequenceNumber,
            boolean active,
            Instant updatedAt) {
        this.accountId = accountId;
        this.customerName = customerName;
        this.currencyCode = currencyCode;
        this.regionCode = regionCode;
        this.availableBalance = availableBalance;
        this.reservedBalance = reservedBalance;
        this.dailyLimit = dailyLimit;
        this.sequenceNumber = sequenceNumber;
        this.active = active;
        this.updatedAt = updatedAt;
    }

    public String getAccountId() { return accountId; }
    public String getCustomerName() { return customerName; }
    public String getCurrencyCode() { return currencyCode; }
    public String getRegionCode() { return regionCode; }
    public BigDecimal getAvailableBalance() { return availableBalance; }
    public BigDecimal getReservedBalance() { return reservedBalance; }
    public BigDecimal getDailyLimit() { return dailyLimit; }
    public long getSequenceNumber() { return sequenceNumber; }
    public boolean isActive() { return active; }
    public Instant getUpdatedAt() { return updatedAt; }
}
```"""

CLASSE_JAVA_EDICAO_REPETITIVA = """```java
package com.napkin.telemetry;

public class TelemetryFrame {
    private final long metric01;
    private final long metric02;
    private final long metric03;
    private final long metric04;
    private final long metric05;
    private final long metric06;
    private final long metric07;
    private final long metric08;
    private final long metric09;
    private final long metric10;
    private final long metric11;
    private final long metric12;
    private final long metric13;
    private final long metric14;
    private final long metric15;
    private final long metric16;

    public TelemetryFrame(
            long metric01, long metric02, long metric03, long metric04,
            long metric05, long metric06, long metric07, long metric08,
            long metric09, long metric10, long metric11, long metric12,
            long metric13, long metric14, long metric15, long metric16) {
        this.metric01 = metric01;
        this.metric02 = metric02;
        this.metric03 = metric03;
        this.metric04 = metric04;
        this.metric05 = metric05;
        this.metric06 = metric06;
        this.metric07 = metric07;
        this.metric08 = metric08;
        this.metric09 = metric09;
        this.metric10 = metric10;
        this.metric11 = metric11;
        this.metric12 = metric12;
        this.metric13 = metric13;
        this.metric14 = metric14;
        this.metric15 = metric15;
        this.metric16 = metric16;
    }

    public long getMetric01() { return metric01; }
    public long getMetric02() { return metric02; }
    public long getMetric03() { return metric03; }
    public long getMetric04() { return metric04; }
    public long getMetric05() { return metric05; }
    public long getMetric06() { return metric06; }
    public long getMetric07() { return metric07; }
    public long getMetric08() { return metric08; }
    public long getMetric09() { return metric09; }
    public long getMetric10() { return metric10; }
    public long getMetric11() { return metric11; }
    public long getMetric12() { return metric12; }
    public long getMetric13() { return metric13; }
    public long getMetric14() { return metric14; }
    public long getMetric15() { return metric15; }
    public long getMetric16() { return metric16; }
}
```"""

CARGAS_OFICIAIS: tuple[CargaBenchmark, ...] = (
    CargaBenchmark(
        chave="prose",
        nome="Prose",
        categoria="Structured English encyclopedic guide",
        descricao=(
            "Clear, structured English technical guide on relational database B-tree indexing, SQL query execution, "
            "write-ahead logging, and ACID transaction guarantees using canonical terminology."
        ),
        sistema="You are a clear, authoritative computer science educator. Write structured English prose directly.",
        codigo_base="",
        instrucao=(
            "Write a comprehensive, clearly structured 900-word beginner-to-intermediate guide in English titled "
            "'How Relational Databases Store Data and Guarantee ACID Transactions'. Organize the guide into "
            "numbered sections covering: (1) Pages and B-Tree Indexes, (2) SQL Parsing and Query Planning, "
            "(3) Atomicity, Consistency, Isolation, and Durability (ACID), and (4) Write-Ahead Logging (WAL) and "
            "Crash Recovery, using clear explanations and standard database terminology."
        ),
    ),
    CargaBenchmark(
        chave="repetitive_prose",
        nome="Repetitive prose",
        categoria="Templated English operational catalog",
        descricao=(
            "24 standardized English cluster-node readiness paragraphs following an invariant sentence template "
            "where only the two-digit node number and rack slot increment."
        ),
        sistema="You generate exact, uniform English operational paragraphs following the requested template verbatim.",
        codigo_base="",
        instrucao=(
            "Write 24 numbered English paragraphs for Node 01 through Node 24. Every paragraph must follow this "
            "exact sentence structure verbatim, changing only the two-digit number XX from 01 to 24:\n"
            "\"Node XX Readiness Report: Primary unified memory controller XX passed full bandwidth verification "
            "with zero corrected parity events, low-latency fabric link XX is synchronized at nominal clock, "
            "and speculative inference worker XX is online and accepting production traffic.\"\n"
            "Output all 24 paragraphs back-to-back without commentary."
        ),
    ),
    CargaBenchmark(
        chave="code_creation",
        nome="Code creation",
        categoria="Idiomatic Java 21 enterprise boilerplate",
        descricao=(
            "Complete Java 21 immutable domain model (`OrderSettlementRecord`) with static `Builder`, "
            "null checks, getters, `with*` copy helpers, `equals`, `hashCode`, and `toString`."
        ),
        sistema="You are a senior Java 21 engineer. Output clean, compilable Java code only, without prose.",
        codigo_base="",
        instrucao=(
            "Write a complete, production-grade Java 21 class `OrderSettlementRecord` in package "
            "`com.napkin.ledger` with 12 private final fields (`settlementId`, `orderId`, `merchantId`, "
            "`customerId`, `currency`, `grossAmount`, `feeAmount`, `netAmount`, `taxAmount`, `batchNumber`, "
            "`settled`, `settledAt`), an all-arguments constructor using `Objects.requireNonNull`, standard "
            "getters, `with*` copy methods for every field, a complete static `Builder` class, `equals`, "
            "`hashCode`, and `toString`. Output only the Java source block."
        ),
    ),
    CargaBenchmark(
        chave="repetitive_code_creation",
        nome="Repetitive code creation",
        categoria="Repetitive Java JSON field decoders",
        descricao=(
            "30 repetitive Java JSON field extraction methods (`decodeField01`..`decodeField30`) with identical "
            "null-check, trim, and fallback boilerplate incrementing only the two-digit field index."
        ),
        sistema="You are a Java code generator. Output only the requested Java class verbatim without explanation.",
        codigo_base="",
        instrucao=(
            "Generate a Java class `JsonPayloadDecoders` containing static methods `decodeField01` through "
            "`decodeField30`. Each method must follow this exact pattern, incrementing only XX from 01 to 30:\n"
            "```java\n"
            "public static String decodeFieldXX(java.util.Map<String, Object> payload, String fallback) {\n"
            "    if (payload == null || !payload.containsKey(\"field_XX\")) {\n"
            "        return fallback;\n"
            "    }\n"
            "    Object rawValue = payload.get(\"field_XX\");\n"
            "    return rawValue != null ? rawValue.toString().trim() : fallback;\n"
            "}\n"
            "```\n"
            "Output the complete Java class with all 30 methods in order."
        ),
    ),
    CargaBenchmark(
        chave="code_edit",
        nome="Code edit",
        categoria="Java class refactoring from base class in context",
        descricao=(
            "Refactor an uploaded 65-line mutable Java `CustomerSettlementAccount` class into a `final` immutable "
            "class adding `Objects.requireNonNull`, `with*` fluent copy methods, `toMap()`, `equals`, `hashCode`, "
            "and a nested `Builder`."
        ),
        sistema="You are a senior Java refactoring assistant. Output the complete refactored Java file without omissions.",
        codigo_base=CLASSE_JAVA_EDICAO,
        instrucao=(
            "Refactor the `CustomerSettlementAccount` Java class above so that:\n"
            "1. The class and all 10 fields are `final`, with `Objects.requireNonNull` validation on all object fields.\n"
            "2. All existing getters are preserved unchanged.\n"
            "3. Add fluent `withAccountId`, `withCustomerName`, `withCurrencyCode`, `withRegionCode`, "
            "`withAvailableBalance`, `withReservedBalance`, `withDailyLimit`, `withSequenceNumber`, `withActive`, "
            "and `withUpdatedAt` copy methods returning a new `CustomerSettlementAccount`.\n"
            "4. Add a `toMap()` method returning `java.util.Map<String, Object>`, plus `equals`, `hashCode`, "
            "`toString`, and a static `Builder` class.\n"
            "Output the complete updated Java source file."
        ),
    ),
    CargaBenchmark(
        chave="repetitive_code_edit",
        nome="Repetitive code edit",
        categoria="Systematic repetitive edit over 16-field Java class",
        descricao=(
            "Extend an uploaded 16-field Java `TelemetryFrame` class by preserving its constructor and 16 getters "
            "and adding uniform `withMetric01..16` copy methods and `validateMetric01..16` range validators."
        ),
        sistema="You are a precise Java refactoring assistant. Output the complete updated Java class without skipping methods.",
        codigo_base=CLASSE_JAVA_EDICAO_REPETITIVA,
        instrucao=(
            "Update the `TelemetryFrame` Java class above and output the complete resulting Java class:\n"
            "1. Keep all 16 `private final long metric01..metric16` fields, the 16-argument constructor, and all "
            "16 `getMetric01..getMetric16` getters intact.\n"
            "2. Add 16 fluent copy methods `withMetric01(long value)` through `withMetric16(long value)`, each "
            "returning `new TelemetryFrame(...)` with only that field replaced.\n"
            "3. Add 16 validation methods `validateMetric01(long min, long max)` through "
            "`validateMetric16(long min, long max)`, each throwing `IllegalArgumentException` if `metricXX < min || metricXX > max`."
        ),
    ),
)

CAMINHO_CORPUS_DOMINIO_PUBLICO = Path(__file__).resolve().parent / "corpus" / "public_domain_scientific_prose.txt"
_CACHE_PARAGRAFOS_CORPUS: dict[str, tuple[list[str], str, int, bool]] = {}
PADRAO_TERMOS_SOBREPOSTOS_CORPUS = re.compile(
    r"\b(?:gutenberg|sql|b-tree|write-ahead\s+logging|acid|java|bigdecimal|requirenonnull|"
    r"telemetryframe|ordersettlementrecord|customersettlementaccount|jsonpayloaddecoders)\b",
    flags=re.IGNORECASE,
)
PALAVRAS_AJUSTE_FINO_INGLES: tuple[str, ...] = (
    "also",
    "thus",
    "here",
    "then",
    "now",
    "still",
    "even",
    "indeed",
)


def carregar_paragrafos_dominio_publico(
    caminho_corpus: Path = CAMINHO_CORPUS_DOMINIO_PUBLICO,
) -> tuple[list[str], str, int, bool]:
    """Carrega e valida o corpus humano em inglês de Domínio Público usado como contexto longo (`>= 4.096` tokens).

    @param caminho_corpus Caminho do arquivo UTF-8 de prosa científica contínua em Domínio Público.
    @return tuple[list[str], str, int, bool] `(lista_paragrafos, sha256_hex, total_palavras, vocabulario_disjunto_verificado)`.
    @throws FileNotFoundError Se o arquivo de corpus não existir em disco.
    @throws RuntimeError Se o corpus estiver truncado (`< 100.000` palavras) ou contiver termos sobrepostos às 6 tarefas.
    @llmdoc Valida em tempo de carga a ausência total de termos de SQL/ACID/B-Tree, Java 21 e marcas externas, mantendo
            os parágrafos cacheados em memória após a primeira leitura para calibração rápida fora do cronômetro.
    """
    chave = str(caminho_corpus.resolve())
    if chave in _CACHE_PARAGRAFOS_CORPUS:
        return _CACHE_PARAGRAFOS_CORPUS[chave]
    if not caminho_corpus.is_file():
        raise FileNotFoundError(f"Public-domain benchmark corpus not found: {caminho_corpus}")
    bruto = caminho_corpus.read_bytes()
    sha = hashlib.sha256(bruto).hexdigest()
    texto = bruto.decode("utf-8")
    casamento_proibido = PADRAO_TERMOS_SOBREPOSTOS_CORPUS.search(texto)
    if casamento_proibido is not None:
        raise RuntimeError(
            f"Public-domain corpus at {caminho_corpus} contains task-overlapping or forbidden term "
            f"{casamento_proibido.group(0)!r}; background context must remain disjoint from SQL and Java tasks."
        )
    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    total_palavras = sum(len(p.split(" ")) for p in paragrafos)
    if len(paragrafos) < 200 or total_palavras < 100_000:
        raise RuntimeError(
            f"Public-domain corpus at {caminho_corpus} is unexpectedly small "
            f"({len(paragrafos)} paragraphs, {total_palavras} words)."
        )
    resultado = (paragrafos, sha, total_palavras, True)
    _CACHE_PARAGRAFOS_CORPUS[chave] = resultado
    return resultado


def extrair_palavras_corpus_dominio_publico(
    semente_prefixo: str,
    minimo_palavras: int,
    caminho_corpus: Path = CAMINHO_CORPUS_DOMINIO_PUBLICO,
) -> list[str]:
    """Extrai uma sequência contínua de palavras de parágrafos consecutivos do corpus de Domínio Público.

    @param semente_prefixo Semente textual determinística (única por vaga/repetição em `cold`; comum por célula em `warm`).
    @param minimo_palavras Quantidade mínima de palavras contínuas a retornar para a busca binária de tokens.
    @param caminho_corpus Caminho do corpus em Domínio Público.
    @return list[str] Lista de palavras contínuas preservando `\\n\\n` nas fronteiras de parágrafo.
    @llmdoc Seleciona o parágrafo inicial via `BLAKE2b(semente_prefixo)` módulo `len(paragrafos)` para que cada requisição
            `cold` percorra uma passagem distinta de capítulos científicos reais (Einstein, Tesla, Faraday, Darwin),
            preservando a coerência natural de parágrafos consecutivos sem repetição curta nem sobreposição com SQL/Java.
    """
    paragrafos, _, _, _ = carregar_paragrafos_dominio_publico(caminho_corpus)
    n_pars = len(paragrafos)
    resumo = hashlib.blake2b(f"PD-CORPUS:{semente_prefixo}".encode("utf-8"), digest_size=8).digest()
    idx_inicial = int.from_bytes(resumo, "little") % n_pars

    palavras: list[str] = []
    passo = 0
    alvo = max(64, int(minimo_palavras))
    while len(palavras) < alvo:
        par = paragrafos[(idx_inicial + passo) % n_pars]
        partes = [w for w in par.split(" ") if w]
        if partes:
            if palavras:
                partes[0] = "\n\n" + partes[0]
            palavras.extend(partes)
        passo += 1
    return palavras


def verificar_energia_e_hardware(exigir_85w: bool = False) -> dict:
    """Inspeciona plano de energia, limite de potência G-Helper (quando instalado) e memória dedicada/física no Windows.

    @param exigir_85w Quando verdadeiro, aborta se G-Helper estiver presente com limite diferente de `85 W` ou fora de
                      `High performance`.
    @return dict Telemetria verificada (`power_status`, `power_detail`, `verified_85w`, `gpu_dedicated_gb`, `ram_gb`).
    @throws RuntimeError Se `exigir_85w` estiver ativo e o limite verificado divergir de `85 W`.
    @llmdoc Reutiliza `conferir_energia`, `memoria_gpu_gb` e `memoria_fisica_gb` de `napkin.cli` para nunca declarar
            `85 W` como fato medido sem registrar o estado real da máquina.
    """
    try:
        from napkin.cli import conferir_energia, memoria_fisica_gb, memoria_gpu_gb

        res_energia = conferir_energia()
        gpu_gb = round(float(memoria_gpu_gb()), 1)
        ram_gb = round(float(memoria_fisica_gb()), 1)
        detalhe_energia = str(res_energia.mensagem)
        verificado_85w = (res_energia.estado == "ok") and ("85 W" in detalhe_energia)
        if exigir_85w and not verificado_85w:
            raise RuntimeError(
                f"85 W power verification failed ({res_energia.estado}: {detalhe_energia}). "
                f"{res_energia.correcao or ''}".strip()
            )
        resumo_os = (
            f"Windows 11, verified {detalhe_energia} (SPL = sPPT = fPPT = 85 W), unlocked session"
            if verificado_85w
            else f"Windows 11 ({res_energia.estado}: {detalhe_energia}; target envelope 85 W SPL=sPPT=fPPT), unlocked session"
        )
        return {
            "power_status": res_energia.estado,
            "power_detail": detalhe_energia,
            "verified_85w": verificado_85w,
            "gpu_dedicated_gb": gpu_gb,
            "physical_ram_gb": ram_gb,
            "os_and_power_summary": resumo_os,
        }
    except RuntimeError:
        raise
    except Exception as exc:
        if exigir_85w:
            raise RuntimeError(f"Could not verify 85 W power envelope: {exc}") from exc
        return {
            "power_status": "unverified",
            "power_detail": f"sensor inspection unavailable ({exc})",
            "verified_85w": False,
            "gpu_dedicated_gb": None,
            "physical_ram_gb": None,
            "os_and_power_summary": (
                "Windows 11 (power sensor unverified; target envelope 85 W SPL=sPPT=fPPT), unlocked session"
            ),
        }


def resolver_binarios_residente(
    args: argparse.Namespace,
    motor_dll_ativa: str,
    caminho_compartilhado: Path,
    caminho_catalogo: str = CATALOGO_PADRAO,
) -> dict:
    """Resolve `residente_pesos.exe`, `persistente.hsaco`, `pesos` e `plano` de produção sem depender de pasta datada fixa.

    @param args Argumentos da CLI (`--resident-exe`, `--hsaco`, `--weights-dir`).
    @param motor_dll_ativa Caminho Windows de `mk395_motor.dll` lido da configuração `B=4`.
    @param caminho_compartilhado Caminho de `compartilhado.json`.
    @param caminho_catalogo Caminho opcional de `producoes.json`.
    @return dict Caminhos resolvidos para o benchmark e retrato dos caminhos originais da produção para restauração.
    @throws FileNotFoundError Se o `residente_pesos.exe` resolvido não existir em disco.
    @llmdoc Precedência para o padrão quando omitido na CLI: `compartilhado.json` ativo -> berço `B73-J3-FAST-P24R102`
            em `producoes.json` -> `residente_pesos.exe` irmão de `motor_dll_ativa` -> `RESIDENTE_EXE_PADRAO`.
    """
    reg_comp: dict = {}
    if caminho_compartilhado.is_file():
        try:
            lido = json.loads(caminho_compartilhado.read_text(encoding="utf-8"))
            if isinstance(lido, dict):
                reg_comp = lido
        except Exception:
            reg_comp = {}

    berco_cat: dict = {}
    if caminho_catalogo and Path(caminho_catalogo).is_file():
        try:
            cat = json.loads(Path(caminho_catalogo).read_text(encoding="utf-8"))
            berco_cat = ((cat.get("bercos") or {}).get("B73-J3-FAST-P24R102")) or {}
        except Exception:
            berco_cat = {}

    irmao_dll = str(Path(motor_dll_ativa).with_name("residente_pesos.exe")) if motor_dll_ativa else ""
    candidatos_res_prod = [
        str(reg_comp.get("residente_exe") or ""),
        str(berco_cat.get("residente_exe") or ""),
        irmao_dll,
        RESIDENTE_EXE_PADRAO,
    ]
    res_prod = next((c for c in candidatos_res_prod if c and Path(c).is_file()), RESIDENTE_EXE_PADRAO)

    contrato = reg_comp.get("contrato_carga") if isinstance(reg_comp.get("contrato_carga"), dict) else {}
    hsaco_cat = str(((berco_cat.get("hsaco") or {}).get("caminho_windows")) or "")
    hsaco_prod = next(
        (c for c in (str(contrato.get("hsaco") or ""), hsaco_cat, HSACO_PADRAO) if c and Path(c).is_file()),
        HSACO_PADRAO,
    )
    pesos_prod = next(
        (c for c in (str(contrato.get("pesos") or ""), PESOS_PADRAO) if c and Path(c).is_dir()),
        PESOS_PADRAO,
    )
    plano_prod = str(berco_cat.get("plano") or "")
    dll_prod_orig = str(reg_comp.get("motor_dll") or "")
    dll_prod = dll_prod_orig if (dll_prod_orig and Path(dll_prod_orig).is_file()) else motor_dll_ativa

    res_bench = args.resident_exe or res_prod
    hsaco_bench = args.hsaco or hsaco_prod
    pesos_bench = args.weights_dir or pesos_prod

    if not Path(res_bench).is_file():
        raise FileNotFoundError(
            f"residente_pesos.exe not found at {res_bench!r}; pass --resident-exe pointing to a valid build."
        )
    if not Path(hsaco_bench).is_file():
        raise FileNotFoundError(f"persistente.hsaco not found at {hsaco_bench!r}; pass --hsaco.")
    if not Path(pesos_bench).is_dir():
        raise FileNotFoundError(f"Weights directory not found at {pesos_bench!r}; pass --weights-dir.")

    return {
        "bench_resident_exe": res_bench,
        "bench_hsaco": hsaco_bench,
        "bench_weights_dir": pesos_bench,
        "prod_resident_exe": res_prod,
        "prod_motor_dll": dll_prod,
        "prod_hsaco": hsaco_prod,
        "prod_weights_dir": pesos_prod,
        "prod_plan_path": plano_prod,
    }


def gravar_texto_atomico(destino: Path, conteudo: str) -> None:
    """Grava `conteudo` UTF-8 em `destino` de forma atômica via arquivo temporário irmão, `fsync` e `os.replace`.

    @param destino Caminho final do arquivo a gravar.
    @param conteudo Texto UTF-8 completo a persistir.
    @return None
    @throws OSError Se a criação, sincronização ou substituição falhar no sistema de arquivos.
    @llmdoc Impede truncamento parcial de `compartilhado.json`, `--output-json` ou `--output-markdown` em caso de
            interrupção ou leitura concorrente por outro processo.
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


def listar_processos_windows() -> tuple[list[str], list[int]]:
    """Lista jogos/LogonUI ativos e os PIDs ativos de `residente_pesos.exe` no Windows.

    @return tuple[list[str], list[int]] `(bloqueadores_ativos, pids_residente)`.
    @llmdoc Usa `tasklist.exe /FO CSV /NH` com `stdin=DEVNULL` para não bloquear em sessões WSL2/Windows.
    """
    saida = subprocess.check_output(
        [TASKLIST_WIN, "/FO", "CSV", "/NH"],
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    bloqueadores = ("dota2.exe", "cs2.exe", "logonui.exe")
    ativos: list[str] = []
    residentes: list[int] = []
    for linha in saida.splitlines():
        partes = [p.strip('"') for p in linha.split('","')]
        if len(partes) < 2 or not partes[0]:
            continue
        nome = partes[0].lower()
        if nome in bloqueadores:
            ativos.append(partes[0])
        if nome == "residente_pesos.exe":
            residentes.append(int(partes[1]))
    return ativos, residentes


def verificar_maquina_quieta(exigir_um_residente: bool = True) -> list[int]:
    """Confere ausência de jogos/tela bloqueada e valida a contagem de `residente_pesos.exe`.

    @param exigir_um_residente Quando verdadeiro, exige exatamente 1 `residente_pesos.exe` ativo.
    @return list[int] Lista de PIDs ativos do `residente_pesos.exe`.
    @throws RuntimeError Se houver jogo/LogonUI ativo ou contagem inválida de residentes.
    @llmdoc Protege a estabilidade da máquina e a validade energética a 85 W (sem Espera Moderna nem disputa de GPU).
    """
    ativos, residentes = listar_processos_windows()
    if ativos:
        raise RuntimeError(f"Benchmark aborted: active game or lock screen detected on Windows: {ativos}")
    if exigir_um_residente and len(residentes) != 1:
        raise RuntimeError(f"Benchmark requires exactly 1 active residente_pesos.exe, found: {residentes}")
    if len(residentes) > 1:
        raise RuntimeError(f"Multiple residente_pesos.exe processes detected: {residentes}")
    return residentes


def obter_identidade_pid(pid: int) -> dict:
    """Lê o par `{PID, criacao_FILETIME}` de um processo Windows via `TransporteWin32`.

    @param pid PID do processo `residente_pesos.exe`.
    @return dict Dicionário `{"PID": int, "criacao_FILETIME": int}`.
    @llmdoc Garante identidade criptográfica/temporal única do residente no `compartilhado.json`.
    """
    tr = TransporteWin32()
    proc = tr._api.OpenProcess(tr.PROCESSO_CONSULTA_LIMITADA, False, pid)
    if not proc:
        tr._falhar("OpenProcess")
    try:
        p, ft = tr._identidade(proc)
        return {"PID": p, "criacao_FILETIME": ft}
    finally:
        tr._api.CloseHandle(proc)


def comando_controle_residente(controle: str, identidade: dict, payload: dict, prazo: float = 20.0) -> dict:
    """Envia um comando JSON ao pipe de controle do `residente_pesos.exe` e devolve a resposta.

    @param controle Nome lógico do pipe de controle do residente.
    @param identidade Par `{PID, criacao_FILETIME}` esperado.
    @param payload Comando JSON (`{"comando": "estado"}` ou `{"comando": "encerrar"}`).
    @param prazo Timeout em segundos.
    @return dict Resposta JSON do residente.
    @llmdoc Usa o transporte nativo Win32 do servidor HTTP.
    """
    tr = TransporteWin32()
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


def terminar_pid_verificado(pid: int, filetime_esperado: int) -> None:
    """Termina um processo Windows verificando estritamente seu par `(PID, criacao_FILETIME)` via `HANDLE` Win32.

    @param pid PID do processo `residente_pesos.exe` a encerrar.
    @param filetime_esperado `criacao_FILETIME` capturado para o mesmo processo antes da chamada.
    @return None
    @throws RuntimeError Se o `(PID, criacao_FILETIME)` do `HANDLE` divergir ou `TerminateProcess` falhar.
    @llmdoc Impede encerrar processo errado caso o Windows tenha reciclado o número de PID.
    """
    tr = TransporteWin32()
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
            _, pids_ainda = listar_processos_windows()
            if int(pid) in pids_ainda:
                tr._falhar("TerminateProcess")
    finally:
        tr._api.CloseHandle(proc)


def encerrar_residente_limpo(
    controle: str | None,
    identidade: dict | None,
    pids_ativos: list[int] | None = None,
    prazo_s: float = 45.0,
) -> None:
    """Solicita encerramento limpo ao `residente_pesos.exe` pelo pipe (com fallback por `HANDLE` verificado em órfãos/retidos).

    @param controle Nome do pipe de controle registrado em `compartilhado.json`, se disponível.
    @param identidade Identidade `{PID, criacao_FILETIME}` registrada em `compartilhado.json`, se disponível.
    @param pids_ativos Lista opcional de PIDs de `residente_pesos.exe` vistos ativos no sistema.
    @param prazo_s Prazo máximo até todos os `residente_pesos.exe` desaparecerem da lista do Windows.
    @return None
    @throws RuntimeError Se algum processo `residente_pesos.exe` não encerrar dentro do prazo.
    @llmdoc Se o pipe falhar ou o PID vivo divergir da identidade gravada em `compartilhado.json` (ex.: residente órfão
            de subida anterior abortada), obtém e reconfirma `(PID, criacao_FILETIME)` de cada `residente_pesos.exe` vivo
            antes de chamar `terminar_pid_verificado`. Aguarda 3 s extras após a saída para o WDDM liberar os ~63 GiB.
    """
    precisa_fallback = True
    pid_reg = int(identidade["PID"]) if isinstance(identidade, dict) and "PID" in identidade else -1
    ft_reg = int(identidade["criacao_FILETIME"]) if isinstance(identidade, dict) and "criacao_FILETIME" in identidade else -1
    if controle and pid_reg > 0 and ft_reg > 0 and (not pids_ativos or pid_reg in pids_ativos):
        try:
            resp = comando_controle_residente(controle, {"PID": pid_reg, "criacao_FILETIME": ft_reg}, {"comando": "encerrar"}, prazo=8.0)
            print(f"  [RESIDENT] clean shutdown reply from PID={pid_reg}: {resp}", flush=True)
            precisa_fallback = bool(pids_ativos and any(p != pid_reg for p in pids_ativos))
        except Exception as exc:
            print(f"  [RESIDENT] control pipe unavailable ({exc}); releasing retained process via verified HANDLE...", flush=True)
            precisa_fallback = True

    if precisa_fallback:
        _, pids_atuais = listar_processos_windows()
        for pid_alvo in pids_atuais:
            if pid_alvo == pid_reg and ft_reg > 0:
                terminar_pid_verificado(pid_alvo, ft_reg)
            else:
                try:
                    id_orfao = obter_identidade_pid(pid_alvo)
                except Exception:
                    continue
                _, pids_reconf = listar_processos_windows()
                if pid_alvo in pids_reconf:
                    print(f"  [RESIDENT] terminating orphan/unregistered residente_pesos.exe PID={pid_alvo}...", flush=True)
                    terminar_pid_verificado(pid_alvo, int(id_orfao["criacao_FILETIME"]))

    limite = time.monotonic() + prazo_s
    while time.monotonic() < limite:
        _, pids = listar_processos_windows()
        if not pids:
            time.sleep(3.0)
            _, pids2 = listar_processos_windows()
            if not pids2:
                return
        time.sleep(0.5)
    raise RuntimeError("Previous residente_pesos.exe did not exit within timeout")


def _residente_no_modo_esperado(est: dict, reg: dict, pid_vivo: int, modo: str) -> bool:
    """Confere pelo estado vivo do `residente_pesos.exe` se o processo `pid_vivo` está limpo e no `modo` solicitado.

    @param est Resposta viva do comando `{"comando": "estado"}` no pipe de controle do residente.
    @param reg Registro lido de `compartilhado.json`.
    @param pid_vivo PID único de `residente_pesos.exe` atualmente ativo no Windows.
    @param modo `'fast'` (`gdn_mxfp4_modo == 6`) ou `'normal'` (`gdn_mxfp4_modo == 0`).
    @return bool `True` somente quando o residente vivo comprova `contaminado == False`, `mxfp4_delta_e8m0 == True`
                 e o modo exato de `gdn_mxfp4` (`6` para `fast`, `0` para `normal`).
    @llmdoc Consulta prioritariamente `est["gdn_mxfp4_modo"]` emitido pelo próprio `residente_pesos.exe`; nunca assume
            que chave ausente (`None`) em `ambiente_diagnostico` significa modo `normal`.
    """
    id_reg = reg.get("identidade_servidor_controle")
    if not isinstance(id_reg, dict) or int(id_reg.get("PID", -1)) != int(pid_vivo):
        return False
    if est.get("contaminado") or not bool(est.get("mxfp4_delta_e8m0")):
        return False
    modo_esperado_int = 6 if modo == "fast" else 0
    modo_vivo = est.get("gdn_mxfp4_modo")
    if type(modo_vivo) is int:
        return modo_vivo == modo_esperado_int

    flag_viva = est.get("gdn_mxfp4")
    cmd_reg = [str(a) for a in (reg.get("comando_residente") or [])]
    gdn_argv = next((a.split("=", 1)[1].strip().lower() for a in cmd_reg if a.startswith("gdn_mxfp4=")), None)
    env_reg = reg.get("ambiente_diagnostico") or {}
    gdn_env = str(env_reg["MK395_GDN_MXFP4"]).strip().lower() if "MK395_GDN_MXFP4" in env_reg and env_reg["MK395_GDN_MXFP4"] is not None else None

    if modo == "fast":
        return (flag_viva is True) and (gdn_argv == "6" or gdn_env == "6")
    if type(flag_viva) is bool:
        return flag_viva is False
    return gdn_argv in ("0", "nao") or gdn_env in ("0", "nao")


def porta_8080_ativa() -> bool:
    """Verifica se há algum processo escutando conexões TCP em `127.0.0.1:8080`.

    @return bool `True` se a porta `127.0.0.1:8080` aceitar conexão TCP, `False` caso contrário.
    @llmdoc Usado para recusar derrubada silenciosa de servidor HTTP quando `--manage-http-8080` não foi autorizado.
    """
    try:
        with socket.create_connection(("127.0.0.1", 8080), timeout=1.0):
            return True
    except OSError:
        return False


def garantir_residente_modo(
    modo: str,
    caminho_compartilhado: Path,
    motor_dll: str,
    residente_exe: str = RESIDENTE_EXE_PADRAO,
    hsaco: str = HSACO_PADRAO,
    pesos: str = PESOS_PADRAO,
    *,
    gerenciar_http_8080: bool = False,
    caminho_plano: str = "",
) -> int:
    """Garante exatamente 1 `residente_pesos.exe` limpo carregado no modo pedido (`'fast'` ou `'normal'`).

    @param modo `'fast'` (`gdn_mxfp4=6`, `mxfp4_delta_e8m0=1`) ou `'normal'` (`gdn_mxfp4=0` `INT8`, `mxfp4_delta_e8m0=1`).
    @param caminho_compartilhado Caminho de `compartilhado.json` atualizado atomicamente via `gravar_texto_atomico`.
    @param motor_dll Caminho Windows da `mk395_motor.dll` ativa.
    @param residente_exe Caminho Windows do `residente_pesos.exe`.
    @param hsaco Caminho Windows do `persistente.hsaco`.
    @param pesos Pasta Windows dos pesos do modelo.
    @param gerenciar_http_8080 Quando verdadeiro, aguarda cessão e para o servidor `napkin.server` em `:8080` antes de
                               trocar o residente; quando falso, falha alto se `:8080` estiver ativa durante uma troca.
    @return int PID do `residente_pesos.exe` pronto.
    @throws RuntimeError Se houver jogo ativo, mais de 1 residente, `:8080` não gerenciada ativa ou falha na subida.
    @llmdoc Confere o modo real diretamente por `est["gdn_mxfp4_modo"]` do processo vivo e mata imediatamente qualquer
            processo recém-criado se a validação pós-`Popen` falhar, impedindo vazamento de `residente_pesos.exe` órfão.
    """
    if modo not in ("fast", "normal"):
        raise ValueError(f"Unsupported mode: {modo!r}")
    pids = verificar_maquina_quieta(exigir_um_residente=False)
    reg_ant: dict = {}
    if caminho_compartilhado.is_file():
        try:
            lido = json.loads(caminho_compartilhado.read_text(encoding="utf-8"))
            if isinstance(lido, dict):
                reg_ant = lido
        except Exception as exc:
            print(f"[RESIDENT][WARN] Could not parse existing {caminho_compartilhado} ({exc}); starting fresh record.", flush=True)

    modo_gdn_int = 6 if modo == "fast" else 0

    if len(pids) == 1:
        ctrl_ant = reg_ant.get("controle") if isinstance(reg_ant.get("controle"), str) else None
        id_ant = reg_ant.get("identidade_servidor_controle") if isinstance(reg_ant.get("identidade_servidor_controle"), dict) else None
        try:
            if not ctrl_ant or not id_ant or int(id_ant.get("PID", -1)) != pids[0]:
                raise RuntimeError(f"Active PID={pids[0]} does not match registrado={id_ant}")
            est = comando_controle_residente(
                ctrl_ant,
                id_ant,
                {"comando": "estado"},
                prazo=8.0,
            )
            if _residente_no_modo_esperado(est, reg_ant, pids[0], modo) and (
                not reg_ant.get("residente_exe")
                or os.path.normcase(str(reg_ant.get("residente_exe"))) == os.path.normcase(residente_exe)
            ):
                print(f"[RESIDENT] Reusing clean active {modo.upper()} resident (PID={pids[0]}).", flush=True)
                return pids[0]
            print(f"[RESIDENT] Switching resident PID={pids[0]} -> mode={modo.upper()} ...", flush=True)
        except Exception as exc:
            print(f"[RESIDENT] Active resident PID={pids[0]} unusable ({exc}); restarting in {modo.upper()} ...", flush=True)

        if porta_8080_ativa():
            if not gerenciar_http_8080:
                raise RuntimeError(
                    "Active listener detected on 127.0.0.1:8080 while switching resident mode; "
                    "pass --manage-http-8080 (and --restore-production to restore production on exit)."
                )
            ceder_e_parar_http_8080()
        encerrar_residente_limpo(ctrl_ant, id_ant, pids_ativos=pids)

    verificar_maquina_quieta(exigir_um_residente=False)
    dia = time.strftime("%Y%m%d")
    tag_modo = "FAST" if modo == "fast" else "NORMAL"
    ctrl_novo = f"mk395-NASCIMENTO-B73-J3-{tag_modo}-P24R102-{dia}-" + secrets.token_hex(16)
    pasta_res = caminho_compartilhado.parent
    pasta_res.mkdir(parents=True, exist_ok=True)
    log_path = pasta_res / f"residente-{dia}-bench-{modo}.log"

    env = os.environ.copy()
    rocm_bins = (
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_core\bin;"
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_devel\bin;"
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_libraries\bin;"
        r"C:\Xilinx\XRT;"
    )
    env["PATH"] = rocm_bins + env.get("PATH", "")
    env["GPU_RESOURCE_CACHE_SIZE"] = "0"
    if modo == "fast":
        env["MK395_GDN_MXFP4"] = "6"
        amb_diag = {"GPU_RESOURCE_CACHE_SIZE": "0", "MK395_GDN_MXFP4": "6"}
    else:
        env["MK395_GDN_MXFP4"] = "0"
        amb_diag = {"GPU_RESOURCE_CACHE_SIZE": "0", "MK395_GDN_MXFP4": "0"}

    argv = [
        residente_exe,
        f"controle={ctrl_novo}",
        f"pesos={pesos}",
        f"hsaco={hsaco}",
        "contexto=262144",
        "manter_vivo=1",
        f"gdn_mxfp4={modo_gdn_int}",
        "mxfp4_delta_e8m0=1",
    ]
    print(f"[RESIDENT] Spawning single clean {modo.upper()} resident ({residente_exe}) ...", flush=True)
    t_ini = time.perf_counter()
    with open(log_path, "wb") as arq_log:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=arq_log,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )

    id_novo: dict | None = None
    try:
        id_novo = obter_identidade_pid(proc.pid)
        limite = time.monotonic() + 180.0
        est_novo = None
        pronto_s = 0.0
        while time.monotonic() < limite:
            if proc.poll() is not None:
                cauda = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"residente_pesos.exe exited prematurely ({proc.returncode}):\n{cauda}")
            texto = log_path.read_text(encoding="utf-8", errors="replace")
            if "RESIDENTE pronto " in texto:
                pronto_s = time.perf_counter() - t_ini
                est_novo = comando_controle_residente(ctrl_novo, id_novo, {"comando": "estado"}, prazo=15.0)
                if est_novo.get("contaminado"):
                    raise RuntimeError(f"Resident started contaminated: {est_novo}")
                if not bool(est_novo.get("mxfp4_delta_e8m0")):
                    raise RuntimeError(f"Resident started without mxfp4_delta_e8m0=true: {est_novo}")
                if "gdn_mxfp4_modo" in est_novo and est_novo.get("gdn_mxfp4_modo") != modo_gdn_int:
                    raise RuntimeError(
                        f"Resident started with gdn_mxfp4_modo={est_novo.get('gdn_mxfp4_modo')} != expected {modo_gdn_int}"
                    )
                break
            time.sleep(0.5)
        if est_novo is None:
            raise RuntimeError("Timed out waiting for RESIDENTE pronto")

        linhas_carga = [
            ln.strip()
            for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip().startswith(("bancos alocados=", "carga shards=", "RESULTADO delta_e8m0_residente "))
        ]
        reg_novo = dict(reg_ant)
        reg_novo["residente_exe"] = residente_exe
        reg_novo["residente_exe_sha256"] = hashlib.sha256(Path(residente_exe).read_bytes()).hexdigest()
        reg_novo["motor_dll"] = motor_dll
        reg_novo["controle"] = ctrl_novo
        reg_novo["controle_prefixo"] = f"mk395-NASCIMENTO-B73-J3-{tag_modo}-P24R102-{dia}"
        reg_novo["trocas"] = []
        reg_novo["estado"] = est_novo
        reg_novo["ambiente_diagnostico"] = amb_diag
        if caminho_plano and Path(caminho_plano).is_file():
            reg_novo["plano_sha256"] = hashlib.sha256(Path(caminho_plano).read_bytes()).hexdigest()
        if isinstance(reg_novo.get("contrato_carga"), dict):
            contrato_novo = dict(reg_novo["contrato_carga"])
            contrato_novo["pesos"] = pesos
            contrato_novo["hsaco"] = hsaco
            reg_novo["contrato_carga"] = contrato_novo
        reg_novo["comando_residente"] = argv
        reg_novo["identidade_servidor_controle"] = id_novo
        reg_novo["pronto_s"] = pronto_s
        if linhas_carga:
            reg_novo["carga_inicial"] = linhas_carga
        gravar_texto_atomico(caminho_compartilhado, json.dumps(reg_novo, indent=2, ensure_ascii=False) + "\n")
    except BaseException:
        if proc.poll() is None:
            if id_novo is not None:
                try:
                    comando_controle_residente(ctrl_novo, id_novo, {"comando": "encerrar"}, prazo=3.0)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    if id_novo is not None:
                        terminar_pid_verificado(proc.pid, int(id_novo["criacao_FILETIME"]))
                    else:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=15.0)
            except Exception:
                pass
            for _ in range(20):
                _, pids_rest = listar_processos_windows()
                if proc.pid not in pids_rest:
                    break
                time.sleep(0.5)
        raise

    print(f"[RESIDENT] {modo.upper()} resident ready in {pronto_s:.2f}s (PID={id_novo['PID']}).", flush=True)
    return int(id_novo["PID"])


def extrair_commit_de_config(caminho_cfg: str) -> str:
    """Extrai o hash curto do commit a partir do caminho `NAPKIN-<sha>-...` em `motor_dll` da configuração.

    @param caminho_cfg Caminho do JSON de configuração do motor.
    @return str Hash curto do commit ou `'unknown'`.
    @llmdoc Funciona no Python Windows mesmo sem `git.exe` ou sobre caminhos UNC `\\\\wsl.localhost\\...`.
    """
    try:
        dados = json.loads(Path(caminho_cfg).read_text(encoding="utf-8"))
        dll = str(dados.get("motor_dll") or "")
        casamento = re.search(r"NAPKIN-([0-9a-f]{7,40})-", dll)
        if casamento:
            return casamento.group(1)
    except Exception:
        pass
    return "unknown"


def parar_http_8080() -> None:
    """Encerra eventual processo `napkin.server` escutando em `127.0.0.1:8080` após a cessão limpa da troca.

    @return None
    @throws RuntimeError Se houver um processo não-NAPKIN escutando na porta `8080`, se o PowerShell falhar ou se a
                         porta `127.0.0.1:8080` continuar ativa após o encerramento.
    @llmdoc Chamado apenas quando `--manage-http-8080` (ou `--restore-production` na restauração final) está ativo, sob
            `PosseWindows(NOME_PEDIDO)`. Usa literais simples no PowerShell (sem interpolação `$var:`) e inspeciona
            `Win32_Process.CommandLine` para jamais matar processo alheio.
    """
    comando = (
        "$ErrorActionPreference = 'Stop'; "
        "$conns = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue; "
        "$pids = @($conns | Select-Object -ExpandProperty OwningProcess -Unique); "
        "foreach ($p in $pids) { "
        "  if (-not $p) { continue } "
        "  $filtro = 'ProcessId = ' + [string]$p; "
        "  $proc = Get-CimInstance -ClassName Win32_Process -Filter $filtro -ErrorAction SilentlyContinue; "
        "  if (-not $proc) { continue } "
        "  $cmd = [string]$proc.CommandLine; "
        "  if ($cmd -match 'napkin\\.server') { "
        "    Stop-Process -Id $p -Force -ErrorAction SilentlyContinue "
        "  } else { "
        "    Write-Output ('FOREIGN_8080:' + [string]$p + ':' + [string]$proc.Name); exit 2 "
        "  } "
        "}"
    )
    res = subprocess.run(
        [POWERSHELL_WIN, "-NoProfile", "-Command", comando],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    detalhe = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    if res.returncode == 2 or "FOREIGN_8080:" in (res.stdout or ""):
        raise RuntimeError(f"Refusing to stop non-NAPKIN listener on port 8080: {detalhe}")
    if res.returncode != 0:
        raise RuntimeError(f"PowerShell failed while stopping HTTP :8080 (rc={res.returncode}): {detalhe}")
    for _ in range(10):
        if not porta_8080_ativa():
            return
        time.sleep(0.5)
    raise RuntimeError("Port 127.0.0.1:8080 remained active after stopping napkin.server")


def inspecionar_dono_porta_8080() -> None:
    """Confere sem derrubar nada se eventual processo escutando em `127.0.0.1:8080` pertence a `napkin.server`.

    @return None
    @throws RuntimeError Se um serviço não-NAPKIN estiver escutando na porta `8080`.
    @llmdoc Falha imediatamente antes do laço de espera de cessão para não bloquear 120 s diante de outro serviço.
    """
    comando = (
        "$ErrorActionPreference = 'Stop'; "
        "$conns = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue; "
        "$pids = @($conns | Select-Object -ExpandProperty OwningProcess -Unique); "
        "foreach ($p in $pids) { "
        "  if (-not $p) { continue } "
        "  $filtro = 'ProcessId = ' + [string]$p; "
        "  $proc = Get-CimInstance -ClassName Win32_Process -Filter $filtro -ErrorAction SilentlyContinue; "
        "  if (-not $proc) { continue } "
        "  $cmd = [string]$proc.CommandLine; "
        "  if ($cmd -notmatch 'napkin\\.server') { "
        "    Write-Output ('FOREIGN_8080:' + [string]$p + ':' + [string]$proc.Name); exit 2 "
        "  } "
        "}"
    )
    res = subprocess.run(
        [POWERSHELL_WIN, "-NoProfile", "-Command", comando],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    detalhe = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    if res.returncode == 2 or "FOREIGN_8080:" in (res.stdout or ""):
        raise RuntimeError(f"Refusing to touch non-NAPKIN listener on port 8080: {detalhe}")
    if res.returncode != 0:
        raise RuntimeError(f"PowerShell failed while inspecting port 8080 listener (rc={res.returncode}): {detalhe}")


def ceder_e_parar_http_8080(prazo_cessao_s: float = 120.0) -> None:
    """Aguarda a cessão limpa da troca em `/api/estado` (sem requisição ativa) e encerra `napkin.server` em `:8080`.

    @param prazo_cessao_s Tempo máximo em segundos aguardando requisição ativa e cessão da sessão antes de recusar.
    @return None
    @throws RuntimeError Se a porta `:8080` pertencer a outro serviço ou se ainda houver geração ativa após o prazo.
    @llmdoc Executado sob `PosseWindows(NOME_PEDIDO)` para que o servidor HTTP devolva a sessão da DLL antes de parar,
            nunca interrompendo à força uma requisição do usuário ainda em geração.
    """
    if not porta_8080_ativa():
        return
    inspecionar_dono_porta_8080()
    limite = time.monotonic() + max(5.0, float(prazo_cessao_s))
    ultimo_estado: dict | None = None
    while time.monotonic() < limite:
        if not porta_8080_ativa():
            return
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/api/estado", timeout=3.0) as resp:
                est = json.loads(resp.read().decode("utf-8"))
            if isinstance(est, dict):
                ultimo_estado = est
                sessao = ((est.get("motor_real") or {}).get("sessao"))
                fila = int(est.get("fila") or 0)
                estado_txt = str(est.get("estado") or "")
                if sessao in ("ausente", None, "") and fila == 0 and estado_txt not in ("lendo", "gerando"):
                    break
        except Exception:
            if not porta_8080_ativa():
                return
        time.sleep(0.5)

    if porta_8080_ativa() and isinstance(ultimo_estado, dict):
        fila_ativa = int(ultimo_estado.get("fila") or 0)
        estado_ativo = str(ultimo_estado.get("estado") or "")
        if fila_ativa > 0 or estado_ativo in ("lendo", "gerando"):
            raise RuntimeError(
                f"Refusing to force-stop HTTP :8080 with active generation in flight after {prazo_cessao_s:.0f}s "
                f"(estado={estado_ativo!r}, fila={fila_ativa}). Wait for completion or stop the client first."
            )
    parar_http_8080()


def restaurar_http_8080(
    config_b4: str,
    *,
    liberar_posse=None,
    python_exe: str = "",
) -> dict:
    """Sobe novamente o servidor HTTP `:8080` em `config_b4` e valida fail-loud `/health`, texto `'OK'` e visão `'Azul'`.

    @param config_b4 Caminho Windows do JSON de configuração de produção (`B41439RMP26FASTR102.json`).
    @param liberar_posse Callback opcional chamado imediatamente após o novo `napkin.server` fazer bind em `:8080` e
                         responder `/health == 200` (antes de `/api/motor/iniciar`, que adquire `PosseWindows`).
    @param python_exe Executável Python Windows para subir `napkin.server` (padrão: `PYTHON_WIN` / `sys.executable`).
    @return dict Resumo com `http_pid`, `health`, `engine_start`, `text_ok` e `vision_azul`.
    @throws RuntimeError Se a porta `:8080` não estiver livre, se o processo morrer, se `/health` falhar ou se as
                         respostas de texto `'OK'` ou visão `'Azul'` falharem.
    @llmdoc Realiza a parada de eventual servidor anterior e o bind da porta `:8080` ainda sob `PosseWindows`, verifica
            `proc.poll() is None` a cada passo e falha alto em qualquer divergência funcional.
    """
    if porta_8080_ativa():
        ceder_e_parar_http_8080()
    if porta_8080_ativa():
        raise RuntimeError("Port 127.0.0.1:8080 is still occupied before spawning restored napkin.server")

    ambiente = os.environ.copy()
    rocm_bins = (
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_core\bin;"
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_devel\bin;"
        r"C:\mk395\rocm\Lib\site-packages\_rocm_sdk_libraries\bin;"
        r"C:\Xilinx\XRT;"
    )
    ambiente["PATH"] = rocm_bins + ambiente.get("PATH", "")
    ambiente["PYTHONPATH"] = str(RAIZ_REPO)
    ambiente["NAPKIN_CATALOG_PATH"] = CATALOGO_PADRAO

    Path(LOG_HTTP_PADRAO).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_HTTP_PADRAO, "ab") as arq_log:
        proc = subprocess.Popen(
            [
                python_exe or PYTHON_WIN,
                "-m",
                "napkin.server",
                "--porta",
                "8080",
                "--endereco",
                "127.0.0.1",
                "--motor",
                "real",
                "--motor-configuracao",
                config_b4,
                "--banco",
                BANCO_HTTP_PADRAO,
            ],
            stdin=subprocess.DEVNULL,
            stdout=arq_log,
            stderr=subprocess.STDOUT,
            env=ambiente,
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )

    try:
        saude_ok = False
        for _ in range(40):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Spawned napkin.server (PID={proc.pid}) exited during startup with code {proc.returncode}"
                )
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3.0) as resp:
                    if resp.status == 200 and proc.poll() is None:
                        saude_ok = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not saude_ok:
            raise RuntimeError("HTTP :8080 did not respond 200 on /health after benchmark restoration")

        if liberar_posse is not None:
            liberar_posse()

        req_ini = urllib.request.Request(
            "http://127.0.0.1:8080/api/motor/iniciar",
            data=b"{}",
            headers={"Content-Type": "application/json", "X-Solicitacao-Local": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req_ini, timeout=180.0) as resp:
            inicio_json = json.loads(resp.read().decode("utf-8"))
        fase_ini = ((inicio_json.get("partida_motor") or {}).get("fase")) or inicio_json.get("fase")
        if fase_ini != "ready":
            raise RuntimeError(f"Restored HTTP :8080 failed to reach 'ready' phase on /api/motor/iniciar: {inicio_json}")

        corpo_ok = json.dumps(
            {
                "model": "qwen3.8-flash-next",
                "messages": [{"role": "user", "content": "Responda apenas com a palavra OK, sem pontuação."}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req_ok = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=corpo_ok,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=60.0) as resp:
            txt_ok = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        if "ok" not in txt_ok.lower():
            raise RuntimeError(f"Restored HTTP :8080 text validation failed (expected 'OK', got {txt_ok!r})")

        from PIL import Image

        img = Image.new("RGB", (256, 256), (0, 80, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        corpo_az = json.dumps(
            {
                "model": "qwen3.8-flash-next",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {
                                "type": "text",
                                "text": "Qual é a cor predominante desta imagem? Responda apenas com uma palavra em português.",
                            },
                        ],
                    }
                ],
                "max_tokens": 12,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req_az = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=corpo_az,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_az, timeout=60.0) as resp:
            txt_azul = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        if "azul" not in txt_azul.lower():
            raise RuntimeError(f"Restored HTTP :8080 vision validation failed (expected 'Azul', got {txt_azul!r})")

        if proc.poll() is not None:
            raise RuntimeError(f"Restored napkin.server (PID={proc.pid}) exited unexpectedly ({proc.returncode})")
    except BaseException:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        raise

    return {
        "http_pid": proc.pid,
        "health": 200,
        "engine_start": inicio_json,
        "text_ok": txt_ok,
        "vision_azul": txt_azul,
    }


def _adaptar_manifesto_para_modo(caminho_manifesto: str, modo: str, destino: Path) -> str:
    """Gera manifesto temporário alinhado ao `modo` (`'fast'` define `gdn_mxfp4=6`; `'normal'` define `gdn_mxfp4=0`).

    @param caminho_manifesto Manifesto de origem.
    @param modo `'fast'` ou `'normal'`.
    @param destino Caminho do arquivo JSON temporário de saída.
    @return str Caminho do manifesto ajustado.
    @llmdoc Define `gdn_mxfp4=0` explícito no modo `'normal'` (impedindo herança acidental de ambiente) e mantém
            `mxfp4_delta_e8m0=sim` (compressão lossless `δ = 0` dos 144 bancos MoE) nos dois modos para usar
            exatamente a mesma pilha de kernels nativos, `DFlash2 T=8`, `Radix` e `Engram` da DLL vigente.
    """
    man = json.loads(Path(caminho_manifesto).read_text(encoding="utf-8"))
    chave_args = "argumentos_HOST" if "argumentos_HOST" in man else "argv_referencia"
    if chave_args in man and isinstance(man[chave_args], list):
        args_orig = [str(a) for a in man[chave_args]]
        filtrados = [a for a in args_orig if not a.startswith(("gdn_mxfp4=", "mxfp4_delta_e8m0="))]
        filtrados.append("gdn_mxfp4=6" if modo == "fast" else "gdn_mxfp4=0")
        filtrados.append("mxfp4_delta_e8m0=sim")
        man[chave_args] = filtrados
    gravar_texto_atomico(destino, json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    return str(destino)


def preparar_config_benchmark(caminho_origem: str, modo: str, pasta_trocas: Path) -> Path:
    """Cria configuração temporária do perfil (`B1`, `B2` ou `B4`) para `modo` (`'fast'` ou `'normal'`).

    @param caminho_origem Caminho do JSON base (`B41439RMP24FASTR102B1.json`, `B2.json` ou `B41439RMP26FASTR102.json`).
    @param modo `'fast'` ou `'normal'`.
    @param pasta_trocas Diretório isolado onde `stderr-HOST.bin` desta troca será gravado.
    @return Path Caminho do arquivo JSON temporário gerado.
    @llmdoc Remove `intervalo_cessao_s` porque o runner já detém `PosseWindows(NOME_PEDIDO)`.
    """
    pasta_trocas.mkdir(parents=True, exist_ok=True)
    dados = json.loads(Path(caminho_origem).read_text(encoding="utf-8"))
    vagas = int(dados.get("vagas", 1))
    dados.pop("intervalo_cessao_s", None)
    dados["diretorio_trocas"] = str(pasta_trocas)

    if "manifesto_referencia" in dados:
        dados["manifesto_referencia"] = _adaptar_manifesto_para_modo(
            dados["manifesto_referencia"],
            modo,
            pasta_trocas.parent / f"man_raiz_{modo}_b{vagas}.json",
        )
    perfis = dados.get("perfis_vagas") or {}
    if str(vagas) in perfis and "manifesto_referencia" in perfis[str(vagas)]:
        perfis[str(vagas)]["manifesto_referencia"] = _adaptar_manifesto_para_modo(
            perfis[str(vagas)]["manifesto_referencia"],
            modo,
            pasta_trocas.parent / f"man_lote_{modo}_b{vagas}.json",
        )

    destino = pasta_trocas.parent / f"cfg_bench_{modo}_b{vagas}.json"
    gravar_texto_atomico(destino, json.dumps(dados, indent=2, ensure_ascii=False) + "\n")
    return destino


def construir_prompt_calibrado(
    motor,
    carga: CargaBenchmark,
    contexto_alvo: int,
    sal: str,
    dica_palavras: list[int] | None = None,
    *,
    modo_cache: str = "cold",
    chave_prefixo_quente: str = "",
) -> tuple[str, int]:
    """Monta a mensagem do usuário calibrada para `contexto_alvo` tokens exatos no regime `cold` ou `warm` Radix.

    @param motor Instância viva de `MotorReal` usada para contagem exata pelo chat template real.
    @param carga Definição da carga oficial.
    @param contexto_alvo `0` (sem preenchimento extra) ou número exato de tokens do prompt (`4096`, `8192`, `32768`...).
    @param sal Identificador determinístico único da vaga/repetição (na abertura de `user` em `cold`; no sufixo final em `warm`).
    @param dica_palavras Lista mutável de 1 elemento guardando o `melhor_n` anterior da mesma célula para ajuste em O(1).
    @param modo_cache `'cold'` (sal único na abertura da mensagem `user`, dentro do 1º bloco Radix de `2.048` tokens,
                      garantindo `0` blocos reusados) ou `'warm'` (prefixo idêntico em todas as vagas/turnos da célula,
                      exigindo `contexto_alvo >= CONTEXTO_MINIMO_WARM_RADIX` [`2.560`] e reusando os blocos de `2.048`
                      tokens anteriores à cauda).
    @param chave_prefixo_quente Semente comum do prefixo compartilhado quando `modo_cache == 'warm'`.
    @return tuple[str, int] `(conteudo_usuario, tokens_exatos)`.
    @throws ValueError Se `modo_cache` for inválido ou `contexto_alvo < CONTEXTO_MINIMO_WARM_RADIX` em `warm`.
    @throws RuntimeError Se não for possível atingir `contexto_alvo` exato.
    @llmdoc Usa `extrair_palavras_corpus_dominio_publico` sobre `benchmarks/corpus/public_domain_scientific_prose.txt`
            para preencher o contexto com prosa científica humana real em Domínio Público (Einstein, Tesla, Faraday e
            Darwin) sem repetição curta e sem sobreposição vocabular com SQL/ACID/B-Tree ou Java 21. Em `warm`, o
            cabeçalho e a passagem do corpus usam `semente_corpo` comum, colocando `[Turn-Tag: {sal}]` apenas
            imediatamente antes de `Task:`, após pelo menos `2.048` tokens comuns.
    """
    if modo_cache not in ("cold", "warm"):
        raise ValueError(f"Unsupported cache_mode: {modo_cache!r}")
    if modo_cache == "warm" and contexto_alvo < CONTEXTO_MINIMO_WARM_RADIX:
        raise ValueError(
            f"Warm Radix mode requires target_context >= {CONTEXTO_MINIMO_WARM_RADIX} tokens "
            f"(2,048-token Radix block + task suffix margin), got {contexto_alvo}"
        )
    variaveis = {"enable_thinking": False}
    semente_corpo = (chave_prefixo_quente or f"WARM-{carga.chave}-{contexto_alvo}") if modo_cache == "warm" else sal

    if modo_cache == "cold":
        partes_nucleo = [f"[Benchmark-Session-ID: {sal}]"]
        if carga.codigo_base:
            partes_nucleo.append("Base source file:\n" + carga.codigo_base)
        partes_nucleo.append("Task:\n" + carga.instrucao)
    else:
        partes_nucleo = [f"[Shared-Workspace-Prefix: {semente_corpo}]"]
        if carga.codigo_base:
            partes_nucleo.append("Base source file:\n" + carga.codigo_base)
        partes_nucleo.append(f"[Turn-Tag: {sal}]\nTask:\n" + carga.instrucao)
    nucleo_sem_recheio = "\n\n".join(partes_nucleo)

    def contar(texto_usuario: str) -> int:
        """Conta os tokens exatos do prompt completo renderizado pelo template do modelo.

        @param texto_usuario Conteúdo candidato da mensagem `user`.
        @return int Total exato de tokens.
        @llmdoc Encapsula `motor.contar_tokens` com `enable_thinking=False`.
        """
        return motor.contar_tokens(
            [{"papel": "user", "conteudo": texto_usuario}],
            sistema=carga.sistema,
            variaveis_template=variaveis,
        )

    tokens_base = contar(nucleo_sem_recheio)
    if contexto_alvo <= 0:
        return nucleo_sem_recheio, tokens_base
    if tokens_base >= contexto_alvo:
        raise RuntimeError(f"Base prompt ({tokens_base} tokens) already exceeds target context {contexto_alvo}")

    if modo_cache == "cold":
        prefixo_fixo = (
            f"[Benchmark-Session-ID: {sal}]\n"
            "Background Public-Domain Scientific Reading Excerpt (follow only the Task at the end):\n"
        )
        sufixo_fixo = "\n\n" + (
            ("Base source file:\n" + carga.codigo_base + "\n\n") if carga.codigo_base else ""
        ) + "Task:\n" + carga.instrucao
    else:
        prefixo_fixo = (
            f"[Shared-Workspace-Prefix: {semente_corpo}]\n"
            "Background Public-Domain Scientific Reading Excerpt (follow only the Task at the end):\n"
        )
        sufixo_fixo = (
            "\n\n"
            + (("Base source file:\n" + carga.codigo_base + "\n\n") if carga.codigo_base else "")
            + f"[Turn-Tag: {sal}]\nTask:\n"
            + carga.instrucao
        )

    estimativa_palavras = int((contexto_alvo - tokens_base) * 1.15) + 1024
    palavras_bloco = extrair_palavras_corpus_dominio_publico(semente_corpo, estimativa_palavras)

    def montar_com_n(qtd_palavras: int) -> str:
        """Monta o prompt candidato com exatamente `qtd_palavras` palavras contínuas do corpus de Domínio Público.

        @param qtd_palavras Quantidade de palavras do trecho de preenchimento.
        @return str Texto completo do usuário.
        @llmdoc Mantém `sufixo_fixo` intacto no fim da janela de contexto.
        """
        recheio = " ".join(palavras_bloco[:qtd_palavras])
        return prefixo_fixo + recheio + sufixo_fixo

    if dica_palavras and 1 <= dica_palavras[0] <= len(palavras_bloco):
        melhor_n = dica_palavras[0]
    else:
        esq, dir_ = 1, len(palavras_bloco)
        melhor_n = esq
        while esq <= dir_:
            meio = (esq + dir_) // 2
            tok = contar(montar_com_n(meio))
            if tok == contexto_alvo:
                melhor_n = meio
                break
            if tok < contexto_alvo:
                melhor_n = meio
                esq = meio + 1
            else:
                dir_ = meio - 1

    texto_cand = montar_com_n(melhor_n)
    tok_cand = contar(texto_cand)
    while tok_cand < contexto_alvo and melhor_n < len(palavras_bloco):
        melhor_n += 1
        texto_cand = montar_com_n(melhor_n)
        tok_cand = contar(texto_cand)
    while tok_cand > contexto_alvo and melhor_n > 1:
        melhor_n -= 1
        texto_cand = montar_com_n(melhor_n)
        tok_cand = contar(texto_cand)

    if dica_palavras is not None:
        if not dica_palavras:
            dica_palavras.append(melhor_n)
        else:
            dica_palavras[0] = melhor_n

    if tok_cand < contexto_alvo:
        faltam = contexto_alvo - tok_cand
        base_recheio = " ".join(palavras_bloco[:melhor_n])
        cauda_ajuste: list[str] = []
        for idx_aj in range(faltam + 4):
            cauda_ajuste.append(PALAVRAS_AJUSTE_FINO_INGLES[idx_aj % len(PALAVRAS_AJUSTE_FINO_INGLES)])
            cand_aj = prefixo_fixo + base_recheio + " " + " ".join(cauda_ajuste) + sufixo_fixo
            tok_aj = contar(cand_aj)
            if tok_aj == contexto_alvo:
                texto_cand = cand_aj
                tok_cand = tok_aj
                break
            if tok_aj > contexto_alvo:
                cauda_ajuste.pop()
                for pont in (",", ";", "."):
                    cand_p = (
                        prefixo_fixo
                        + base_recheio
                        + (" " + " ".join(cauda_ajuste) if cauda_ajuste else "")
                        + pont
                        + sufixo_fixo
                    )
                    if contar(cand_p) == contexto_alvo:
                        texto_cand = cand_p
                        tok_cand = contexto_alvo
                        break
                if tok_cand == contexto_alvo:
                    break

    if tok_cand != contexto_alvo:
        raise RuntimeError(f"Token calibration landed on {tok_cand} instead of exact {contexto_alvo}")
    if modo_cache == "warm":
        marcador_cauda = f"[Turn-Tag: {sal}]"
        pos_marcador = texto_cand.index(marcador_cauda)
        tok_vazio = contar("")
        tok_cauda = max(0, contar(texto_cand[pos_marcador:]) - tok_vazio)
        tok_prefixo_minimo = contexto_alvo - tok_cauda - 18
        if tok_prefixo_minimo < 2048:
            raise ValueError(
                f"Warm Radix prompt for target_context={contexto_alvo} guarantees only {tok_prefixo_minimo} shared "
                "prefix tokens before [Turn-Tag] (< 2,048 Radix block size); increase target_context."
            )
    return texto_cand, tok_cand


def rodar_fluxo_vaga(
    motor,
    pedido: dict,
    *,
    exigir_frio: bool = True,
    min_tokens_reaproveitados: int = 0,
) -> dict:
    """Consome `motor.gerar(pedido)` gravando carimbos de tempo de alta resolução para cada marco de prefill e decode.

    @param motor Instância viva de `MotorReal`.
    @param pedido Dicionário de pedido interno (`temperatura` configurável, `enable_thinking=False`).
    @param exigir_frio Quando verdadeiro (`cold`), falha alto se qualquer token do prefixo vier do cache Radix.
    @param min_tokens_reaproveitados Piso mínimo obrigatório de `tokens_reaproveitados` quando `warm` (`>= 2048`).
    @return dict Traço completo da vaga (`t_inicio`, `marcos_prefill`, `t_gerando`, `marcos_decode`, `tokens_reaproveitados`...).
    @throws RuntimeError Se o fluxo emitir evento `erro`, encerrar sem `fim` ou violar o contrato `cold`/`warm` de cache.
    @llmdoc Como a sessão já foi aberta com `iniciar_motor()`, `t_inicio` corresponde ao início efetivo da inferência.
    """
    t_chamada = time.perf_counter()
    t_inicio = None
    t_gerando = None
    t_fim_ev = None
    marcos_prefill: list[tuple[float, float]] = []
    marcos_decode: list[tuple[float, int]] = []
    inicio_ev = None
    fim_ev = None
    partes_texto: list[str] = []

    for ev in motor.gerar(pedido):
        agora = time.perf_counter()
        tipo = ev.get("tipo")
        if tipo == "inicio":
            t_inicio = agora
            inicio_ev = ev
        elif tipo == "fase":
            fase = ev.get("fase")
            if fase == "lendo":
                prog = float(ev.get("progresso") or 0.0)
                if prog > 0.0:
                    marcos_prefill.append((agora, prog))
            elif fase == "gerando":
                t_gerando = agora
        elif tipo == "texto":
            delta_txt = ev.get("delta") if "delta" in ev else ev.get("texto", "")
            if delta_txt:
                partes_texto.append(delta_txt)
                marcos_decode.append((agora, max(1, len(delta_txt.encode("utf-8")))))
        elif tipo == "erro":
            raise RuntimeError(f"Engine error on request {pedido.get('id')}: {ev}")
        elif tipo == "fim":
            t_fim_ev = agora
            fim_ev = ev

    if fim_ev is None or inicio_ev is None:
        raise RuntimeError(f"Stream ended without inicio/fim on request {pedido.get('id')}")
    if t_inicio is None:
        t_inicio = t_chamada
    if t_gerando is None:
        t_gerando = marcos_decode[0][0] if marcos_decode else (t_fim_ev or time.perf_counter())

    reaproveitados_previsto_ini = inicio_ev.get("tokens_reaproveitados")
    info_mr = fim_ev.get("motor_real") or {}
    info_lt = fim_ev.get("lote") or {}
    if info_lt.get("tokens_reaproveitados") is not None:
        reaproveitados_efetivo: int | None = int(info_lt["tokens_reaproveitados"])
    elif info_mr.get("tokens_reaproveitados") is not None:
        reaproveitados_efetivo = int(info_mr["tokens_reaproveitados"])
    else:
        reaproveitados_efetivo = None

    if reaproveitados_efetivo is None:
        if exigir_frio or min_tokens_reaproveitados > 0:
            raise RuntimeError(
                f"Engine fim event omitted actual tokens_reaproveitados on request {pedido.get('id')}: "
                f"motor_real={info_mr}, lote={info_lt}"
            )
        reaproveitados_efetivo = 0

    if exigir_frio and reaproveitados_efetivo != 0:
        raise RuntimeError(
            f"Unexpected Radix prefix hit during cold benchmark ({pedido.get('id')}): "
            f"effective={reaproveitados_efetivo} (predicted_inicio={reaproveitados_previsto_ini})"
        )
    if min_tokens_reaproveitados > 0 and reaproveitados_efetivo < min_tokens_reaproveitados:
        raise RuntimeError(
            f"Radix warm benchmark ({pedido.get('id')}) effectively reused only {reaproveitados_efetivo} tokens "
            f"(expected >= {min_tokens_reaproveitados}; predicted_inicio={reaproveitados_previsto_ini})"
        )

    t_ultimo_tok = (
        marcos_decode[-1][0]
        if len(marcos_decode) >= 2
        else (t_fim_ev if (t_fim_ev is not None and t_fim_ev > t_gerando) else (marcos_decode[-1][0] if marcos_decode else t_gerando))
    )
    fonte_aceitacao = str(
        info_lt.get("fonte_mtp_aceitacao")
        or info_mr.get("fonte_mtp_aceitacao")
        or ("stderr" if (fim_ev.get("metricas") or {}).get("mtp_aceitacao") is not None else "")
    )

    return {
        "id": pedido.get("id"),
        "t_inicio": t_inicio,
        "t_gerando": t_gerando,
        "t_ultimo_token": t_ultimo_tok,
        "marcos_prefill": marcos_prefill,
        "marcos_decode": marcos_decode,
        "tokens_prompt": int(inicio_ev["tokens_prompt"]),
        "tokens_reaproveitados": reaproveitados_efetivo,
        "tokens_saida": int(fim_ev["tokens_saida"]),
        "motivo": fim_ev.get("motivo"),
        "metricas": fim_ev.get("metricas") or {},
        "fonte_mtp_aceitacao": fonte_aceitacao,
        "lote": info_lt,
        "amostra_texto": "".join(partes_texto)[:180],
    }


def ponderar_eventos_decode_pos_ttft(
    marcos_decode: list[tuple[float, int]],
    tokens_saida: int,
    t_ultimo_token: float,
    limiar_rajada_s: float = 0.003,
) -> list[tuple[float, float]]:
    """Converte os eventos `texto` pós-TTFT de uma vaga em marcos de conclusão de passo GPU ponderados por bytes UTF-8.

    @param marcos_decode Lista de `(instante_s, bytes_utf8)` não vazios emitidos pela vaga (incluindo o 1º token do TTFT).
    @param tokens_saida Total exato de tokens gerados pela vaga segundo o evento `fim` do motor.
    @param t_ultimo_token Instante final de decode da vaga caso só exista 1 evento `texto` emitido.
    @param limiar_rajada_s Janela máxima (`3 ms`) para fundir tokens emitidos em rajada pelo mesmo passo de verificação
                           especulativa (`MTP k=3` ou `DFlash2 / Prompt Lookup T=8`).
    @return list[tuple[float, float]] Marcos `(instante_fim_passo_s, tokens_ponderados_passo)` cuja soma vale `tokens_saida - 1`.
    @llmdoc Elimina distorções causadas por deltas vazios suprimidos (bytes UTF-8 parciais / buffer de parada) e por
            rajadas instantâneas de até 8 tokens num único passo GPU (`< 0,2 ms` no Python vs `>= 20 ms` por passo GPU).
    """
    n_gerados_pos = max(0, int(tokens_saida) - 1)
    if n_gerados_pos <= 0:
        return []
    marcos_pos = marcos_decode[1:] if len(marcos_decode) > 1 else []
    if not marcos_pos:
        return [(t_ultimo_token, float(n_gerados_pos))]
    soma_bytes = float(sum(max(1, int(b)) for _, b in marcos_pos))
    escala = float(n_gerados_pos) / max(1.0, soma_bytes)
    ponderados = [(inst, float(max(1, int(b))) * escala) for inst, b in marcos_pos]

    agrupados: list[tuple[float, float]] = []
    inst_passo, peso_passo = ponderados[0]
    for inst, peso in ponderados[1:]:
        if (inst - inst_passo) <= limiar_rajada_s:
            inst_passo = inst
            peso_passo += peso
        else:
            agrupados.append((inst_passo, peso_passo))
            inst_passo, peso_passo = inst, peso
    agrupados.append((inst_passo, peso_passo))
    return agrupados


def janelas_taxa_decode(
    eventos_ordenados: list[tuple[float, float]],
    t_ini: float,
    t_fim: float,
    janela_min_s: float = 0.50,
    tokens_min_janela: float = 16.0,
    *,
    ancorar_primeiro_marco: bool = False,
) -> list[float]:
    """Particiona os passos de decode concluídos em `[t_ini, t_fim]` em janelas consecutivas e calcula `tok/s` de cada uma.

    @param eventos_ordenados Lista ordenada de `(instante_fim_passo_s, tokens_passo)` dentro da janela ativa de decode.
    @param t_ini Instante inicial do intervalo estacionário de decode.
    @param t_fim Instante final do intervalo estacionário de decode.
    @param janela_min_s Duração mínima de cada sub-janela em segundos (`0,50 s` por padrão, cobrindo múltiplos passos GPU).
    @param tokens_min_janela Quantidade mínima de tokens acumulados por sub-janela.
    @param ancorar_primeiro_marco Quando verdadeiro (`B >= 2`), ancora `cursor_t` na conclusão do 1º passo `> t_ini`
                                  (excluindo os tokens desse passo em voo iniciado antes de `t_ini`) para eliminar
                                  inflação de borda (*fencepost*).
    @return list[float] Taxas `tok/s` de cada sub-janela medida entre fronteiras completas de passos GPU.
    @llmdoc Em `B >= 2`, `eventos_ordenados` reúne os passos concluídos por todas as `B` vagas enquanto todas decodificam
            simultaneamente (`[max(t_gerando), min(t_ultimo_token)]`), medindo a vazão agregada real sem picos espúrios.
    """
    taxas: list[float] = []
    if t_fim <= t_ini or not eventos_ordenados:
        return taxas
    filtrados = [(inst, peso) for inst, peso in eventos_ordenados if t_ini < inst <= t_fim]
    if not filtrados:
        return taxas

    if ancorar_primeiro_marco and len(filtrados) >= 2:
        cursor_t = filtrados[0][0]
        restantes = filtrados[1:]
    else:
        cursor_t = t_ini
        restantes = filtrados

    acum_tokens = 0.0
    ultimo_inst = cursor_t
    for instante, peso in restantes:
        acum_tokens += peso
        ultimo_inst = instante
        dt = instante - cursor_t
        if dt >= janela_min_s and acum_tokens >= tokens_min_janela:
            taxas.append(acum_tokens / dt)
            cursor_t = instante
            acum_tokens = 0.0
    dt_cauda = ultimo_inst - cursor_t
    if acum_tokens >= tokens_min_janela and dt_cauda >= (0.5 * janela_min_s):
        taxas.append(acum_tokens / dt_cauda)
    elif not taxas:
        dt_total = (ultimo_inst - filtrados[0][0]) if (ancorar_primeiro_marco and len(filtrados) >= 2) else (t_fim - t_ini)
        total_tok = sum(p for _, p in restantes)
        if total_tok > 0 and dt_total > 1e-6:
            taxas.append(total_tok / dt_total)
    return taxas


def executar_celula(
    motor,
    modo: str,
    vagas: int,
    contexto_alvo: int,
    carga: CargaBenchmark,
    max_tokens_saida: int,
    repeticoes: int,
    *,
    temperatura: float = 0.0,
    modo_cache: str = "cold",
    permitir_sobreposicao_parcial: bool = False,
) -> dict:
    """Executa uma célula `(modo, modo_cache, temperatura, B, contexto, carga)` e consolida `min/avg/max tok/s`.

    @param motor Instância viva de `MotorReal` já iniciada com `vagas` slots.
    @param modo `'fast'` ou `'normal'`.
    @param vagas Tamanho do lote concorrente (`1`, `2` ou `4`).
    @param contexto_alvo Contexto alvo por vaga (`0`, `4096`, `8192`, `32768`...).
    @param carga Carga oficial em inglês.
    @param max_tokens_saida Orçamento de saída por vaga para garantir sobreposição estacionária de decode em `B >= 2`.
    @param repeticoes Quantidade de baterias independentes para esta célula.
    @param temperatura Temperatura enviada em cada pedido (`0.0` greedy determinístico).
    @param modo_cache `'cold'` (`tokens_reaproveitados == 0`) ou `'warm'` (semeia 1 passe de prefixo Radix fora do
                      cronômetro e mede a restauração + prefill incremental nas `B` vagas).
    @param permitir_sobreposicao_parcial Quando falso (padrão oficial), falha alto em `B >= 2` se não houver janela real
                                         de sobreposição concorrente `B`-way; quando verdadeiro, usa a união dos intervalos
                                         ativos e marca `overlap_fallback_count > 0` para anotação explícita no relatório.
    @return dict Métricas completas da célula (`mode`, `cache_mode`, `temperature`, `prefill_tok_s`, `decode_tok_s`...).
    @throws RuntimeError Se surgir jogo/LogonUI durante a célula, se `tokens_prompt` do motor divergir da calibração ou
                         se faltar sobreposição `B`-way em `B >= 2` sem `permitir_sobreposicao_parcial`.
    @llmdoc Pré-calibra todos os prompts fora do cronômetro e valida `verificar_maquina_quieta` antes e logo após cada
            bateria. No modo `'warm'` com `contexto_alvo >= CONTEXTO_MINIMO_WARM_RADIX` (`2.560`), executa uma requisição
            de aquecimento (`max_tokens=16`) antes da medição para popular os blocos de `2.048` tokens da árvore Radix e
            exige `tokens_reaproveitados >= 2048` em todas as vagas medidas.
    """
    if modo_cache == "warm" and contexto_alvo < CONTEXTO_MINIMO_WARM_RADIX:
        raise ValueError(f"Warm Radix cell requires target_context >= {CONTEXTO_MINIMO_WARM_RADIX}, got {contexto_alvo}")
    dica_palavras: list[int] = []
    chave_quente = f"WARM-{modo.upper()}-T{temperatura:.3f}-B{vagas:02d}-CTX{contexto_alvo:06d}-{carga.chave}"
    prompt_aquecimento: str | None = None
    if modo_cache == "warm":
        prompt_aquecimento, _ = construir_prompt_calibrado(
            motor,
            carga,
            contexto_alvo,
            f"PRIME-T{temperatura:.3f}",
            dica_palavras,
            modo_cache="warm",
            chave_prefixo_quente=chave_quente,
        )

    baterias_prompts: list[list[tuple[str, int]]] = []
    for r in range(repeticoes):
        lote_prompts: list[tuple[str, int]] = []
        for s in range(vagas):
            sal = (
                f"T{temperatura:.3f}-R{r:02d}-S{s:02d}"
                if modo_cache == "warm"
                else f"{modo.upper()}-T{temperatura:.3f}-B{vagas:02d}-CTX{contexto_alvo:06d}-{carga.chave}-R{r:02d}-S{s:02d}"
            )
            texto_usr, n_tok = construir_prompt_calibrado(
                motor,
                carga,
                contexto_alvo,
                sal,
                dica_palavras,
                modo_cache=modo_cache,
                chave_prefixo_quente=chave_quente,
            )
            lote_prompts.append((texto_usr, n_tok))
        baterias_prompts.append(lote_prompts)

    if modo_cache == "warm" and prompt_aquecimento is not None:
        ped_prime = {
            "id": f"prime_{modo}_t{temperatura:.3f}_b{vagas}_c{contexto_alvo}_{carga.chave}",
            "sistema": carga.sistema,
            "mensagens": [{"papel": "user", "conteudo": prompt_aquecimento}],
            "max_tokens": 16,
            "temperatura": float(temperatura),
            "parar": [],
            "variaveis_template": {"enable_thinking": False},
        }
        rodar_fluxo_vaga(motor, ped_prime, exigir_frio=False, min_tokens_reaproveitados=0)

    exigir_frio = modo_cache == "cold"
    piso_reuso = 2048 if modo_cache == "warm" else 0

    amostras_prefill: list[float] = []
    soma_tokens_prefill = 0.0
    soma_tokens_prefill_novos = 0.0
    soma_tokens_reaproveitados = 0
    soma_tempo_prefill_s = 0.0

    amostras_decode: list[float] = []
    soma_tokens_decode_estacionario = 0.0
    soma_tempo_decode_estacionario_s = 0.0
    soma_sobreposicao_s = 0.0
    quedas_sobreposicao = 0
    soma_aceitacao: list[float] = []
    fontes_aceitacao: set[str] = set()
    tokens_prompt_vaga = baterias_prompts[0][0][1]
    tokens_saida_total = 0

    for r, lote_prompts in enumerate(baterias_prompts):
        verificar_maquina_quieta(exigir_um_residente=True)
        pedidos = [
            {
                "id": f"bench_{modo}_{modo_cache}_t{temperatura:.3f}_b{vagas}_c{contexto_alvo}_{carga.chave}_r{r}_s{s}",
                "sistema": carga.sistema,
                "mensagens": [{"papel": "user", "conteudo": lote_prompts[s][0]}],
                "max_tokens": max_tokens_saida,
                "temperatura": float(temperatura),
                "parar": [],
                "variaveis_template": {"enable_thinking": False},
            }
            for s in range(vagas)
        ]

        with ThreadPoolExecutor(max_workers=vagas) as pool:
            futuros = [
                pool.submit(
                    rodar_fluxo_vaga,
                    motor,
                    ped,
                    exigir_frio=exigir_frio,
                    min_tokens_reaproveitados=piso_reuso,
                )
                for ped in pedidos
            ]
            tracos = [f.result() for f in futuros]

        verificar_maquina_quieta(exigir_um_residente=True)
        for s, tr in enumerate(tracos):
            esperado_tok = int(lote_prompts[s][1])
            if int(tr["tokens_prompt"]) != esperado_tok or (contexto_alvo > 0 and int(tr["tokens_prompt"]) != contexto_alvo):
                raise RuntimeError(
                    f"Prompt token calibration mismatch on {tr['id']}: engine reported tokens_prompt={tr['tokens_prompt']}, "
                    f"calibrated={esperado_tok}, target_context={contexto_alvo}"
                )

        t_ini_lote = min(tr["t_inicio"] for tr in tracos)
        t_fim_prefill_lote = max(tr["t_gerando"] for tr in tracos)
        tok_prefill_lote = sum(float(tr["tokens_prompt"]) for tr in tracos)
        tok_reuso_lote = sum(int(tr.get("tokens_reaproveitados") or 0) for tr in tracos)
        tok_novos_lote = max(0.0, tok_prefill_lote - float(tok_reuso_lote))
        dur_prefill_lote = max(1e-6, t_fim_prefill_lote - t_ini_lote)
        soma_tokens_prefill += tok_prefill_lote
        soma_tokens_prefill_novos += tok_novos_lote
        soma_tokens_reaproveitados += tok_reuso_lote
        soma_tempo_prefill_s += dur_prefill_lote

        if vagas == 1:
            tr0 = tracos[0]
            ttft_motor_s = float((tr0["metricas"].get("ttft_ms") or (dur_prefill_lote * 1000.0))) / 1000.0
            taxa_bateria = float(tr0["tokens_prompt"]) / max(1e-6, ttft_motor_s)
            adicionou_fatia = False
            if modo_cache == "cold" and len(tr0["marcos_prefill"]) >= 2:
                t_ant = tr0["t_inicio"]
                prog_ant = 0.0
                for t_marco, prog in tr0["marcos_prefill"]:
                    dt = t_marco - t_ant
                    d_tok = (prog - prog_ant) * float(tr0["tokens_prompt"])
                    if dt >= 0.05 and d_tok >= 1024.0:
                        amostras_prefill.append(d_tok / dt)
                        adicionou_fatia = True
                    t_ant = t_marco
                    prog_ant = prog
            if not adicionou_fatia:
                amostras_prefill.append(taxa_bateria)
        else:
            adicionou_fatia_lote = False
            if modo_cache == "cold":
                eventos_pf_lote: list[tuple[float, int, float]] = []
                for idx_s, tr in enumerate(tracos):
                    for t_marco, prog in tr["marcos_prefill"]:
                        eventos_pf_lote.append((t_marco, idx_s, prog))
                eventos_pf_lote.sort(key=lambda x: x[0])
                if len(eventos_pf_lote) >= 2:
                    progs_vaga = [0.0] * vagas
                    t_ant_lote = t_ini_lote
                    tok_ant_lote = 0.0
                    for t_marco, idx_s, prog in eventos_pf_lote:
                        if prog > progs_vaga[idx_s]:
                            progs_vaga[idx_s] = prog
                        tok_acum = sum(progs_vaga[k] * float(tracos[k]["tokens_prompt"]) for k in range(vagas))
                        dt = t_marco - t_ant_lote
                        d_tok = tok_acum - tok_ant_lote
                        if dt >= 0.10 and d_tok >= float(2048 * vagas):
                            amostras_prefill.append(d_tok / dt)
                            adicionou_fatia_lote = True
                            t_ant_lote = t_marco
                            tok_ant_lote = tok_acum
            if not adicionou_fatia_lote:
                amostras_prefill.append(tok_prefill_lote / dur_prefill_lote)

        for tr in tracos:
            if tr["tokens_saida"] < 2:
                raise RuntimeError(
                    f"Benchmark request {tr['id']} generated only {tr['tokens_saida']} output token(s) "
                    f"(stop_reason={tr['motivo']!r}); at least 2 output tokens are required to measure decode tok/s."
                )
            if tr["t_ultimo_token"] <= tr["t_gerando"]:
                raise RuntimeError(
                    f"Benchmark request {tr['id']} has non-positive post-TTFT decode duration "
                    f"(t_gerando={tr['t_gerando']:.6f}, t_ultimo_token={tr['t_ultimo_token']:.6f})."
                )
            tokens_saida_total += tr["tokens_saida"]
            ac = tr["metricas"].get("mtp_aceitacao")
            if ac is not None:
                soma_aceitacao.append(float(ac))
                if tr.get("fonte_mtp_aceitacao"):
                    fontes_aceitacao.add(str(tr["fonte_mtp_aceitacao"]))

        if vagas == 1:
            tr0 = tracos[0]
            t_dec_ini = tr0["t_gerando"]
            t_dec_fim = tr0["t_ultimo_token"]
            n_gerados_pos = tr0["tokens_saida"] - 1
            eventos_dec = ponderar_eventos_decode_pos_ttft(tr0["marcos_decode"], tr0["tokens_saida"], t_dec_fim)
            dur_dec = t_dec_fim - t_dec_ini
            soma_tokens_decode_estacionario += float(n_gerados_pos)
            soma_tempo_decode_estacionario_s += dur_dec
            soma_sobreposicao_s += dur_dec
            amostras_decode.extend(
                janelas_taxa_decode(
                    eventos_dec,
                    t_dec_ini,
                    t_dec_fim,
                    janela_min_s=0.50,
                    tokens_min_janela=16.0,
                    ancorar_primeiro_marco=False,
                )
            )
        else:
            t_sobre_ini = max(tr["t_gerando"] for tr in tracos)
            t_sobre_fim = min(tr["t_ultimo_token"] for tr in tracos)
            eventos_lote: list[tuple[float, float]] = []
            for tr in tracos:
                marcos_iter = ponderar_eventos_decode_pos_ttft(
                    tr["marcos_decode"],
                    tr["tokens_saida"],
                    tr["t_ultimo_token"],
                )
                for inst, peso_inst in marcos_iter:
                    if t_sobre_ini < inst <= t_sobre_fim:
                        eventos_lote.append((inst, peso_inst))
            eventos_lote.sort(key=lambda par: par[0])
            if t_sobre_fim > t_sobre_ini and eventos_lote:
                if len(eventos_lote) >= 2 and (eventos_lote[-1][0] - eventos_lote[0][0]) >= 0.20:
                    tok_sobre = sum(p for _, p in eventos_lote[1:])
                    dur_sobre = eventos_lote[-1][0] - eventos_lote[0][0]
                else:
                    tok_sobre = sum(p for _, p in eventos_lote)
                    dur_sobre = t_sobre_fim - t_sobre_ini
                soma_tokens_decode_estacionario += tok_sobre
                soma_tempo_decode_estacionario_s += dur_sobre
                soma_sobreposicao_s += (t_sobre_fim - t_sobre_ini)
                amostras_decode.extend(
                    janelas_taxa_decode(
                        eventos_lote,
                        t_sobre_ini,
                        t_sobre_fim,
                        janela_min_s=0.50,
                        tokens_min_janela=float(16 * vagas),
                        ancorar_primeiro_marco=True,
                    )
                )
            else:
                if not permitir_sobreposicao_parcial:
                    detalhes_vagas = [
                        (tr["id"], tr["tokens_saida"], tr["motivo"], round(tr["t_ultimo_token"] - tr["t_gerando"], 3))
                        for tr in tracos
                    ]
                    raise RuntimeError(
                        f"Missing {vagas}-way concurrent decode overlap in cell ({modo}, {modo_cache}, T={temperatura}, "
                        f"B={vagas}, ctx={contexto_alvo}, {carga.chave}): t_sobre_ini={t_sobre_ini:.3f}, "
                        f"t_sobre_fim={t_sobre_fim:.3f}, slots={detalhes_vagas}. Increase --max-tokens* or pass "
                        "--allow-partial-overlap to permit annotated partial-overlap union fallback."
                    )
                quedas_sobreposicao += 1
                tok_bateria = sum(float(tr["tokens_saida"] - 1) for tr in tracos)
                intervalos_dec = sorted((tr["t_gerando"], tr["t_ultimo_token"]) for tr in tracos)
                dur_uniao = 0.0
                ini_cur, fim_cur = intervalos_dec[0]
                for ini_prox, fim_prox in intervalos_dec[1:]:
                    if ini_prox <= fim_cur:
                        fim_cur = max(fim_cur, fim_prox)
                    else:
                        dur_uniao += fim_cur - ini_cur
                        ini_cur, fim_cur = ini_prox, fim_prox
                dur_uniao += fim_cur - ini_cur
                soma_tokens_decode_estacionario += tok_bateria
                soma_tempo_decode_estacionario_s += dur_uniao
                amostras_decode.append(tok_bateria / max(1e-6, dur_uniao))

    prefill_avg = soma_tokens_prefill / max(1e-6, soma_tempo_prefill_s)
    prefill_novos_avg = soma_tokens_prefill_novos / max(1e-6, soma_tempo_prefill_s)
    if not amostras_prefill:
        amostras_prefill = [prefill_avg]
    prefill_min = min(min(amostras_prefill), prefill_avg)
    prefill_max = max(max(amostras_prefill), prefill_avg)

    decode_avg = soma_tokens_decode_estacionario / max(1e-6, soma_tempo_decode_estacionario_s)
    if not amostras_decode:
        amostras_decode = [decode_avg]
    decode_min = min(min(amostras_decode), decode_avg)
    decode_max = max(max(amostras_decode), decode_avg)

    aceitacao_media = (sum(soma_aceitacao) / len(soma_aceitacao)) if soma_aceitacao else None
    reuso_por_vaga = round(soma_tokens_reaproveitados / float(max(1, repeticoes * vagas)))

    return {
        "mode": modo,
        "cache_mode": modo_cache,
        "temperature": round(float(temperatura), 3),
        "batch_size": vagas,
        "target_context": contexto_alvo,
        "prompt_tokens_per_slot": tokens_prompt_vaga,
        "cached_tokens_per_slot": reuso_por_vaga,
        "total_prompt_tokens_per_batch": tokens_prompt_vaga * vagas,
        "workload_key": carga.chave,
        "workload_name": carga.nome,
        "trials": repeticoes,
        "max_output_tokens_per_slot": max_tokens_saida,
        "total_output_tokens": tokens_saida_total,
        "steady_state_overlap_s": round(soma_sobreposicao_s / float(max(1, repeticoes)), 3),
        "overlap_fallback_count": quedas_sobreposicao,
        "prefill_tok_s": {
            "min": round(prefill_min, 1),
            "avg": round(prefill_avg, 1),
            "max": round(prefill_max, 1),
            "computed_new_avg": round(prefill_novos_avg, 1),
            "samples": len(amostras_prefill),
        },
        "decode_tok_s": {
            "min": round(decode_min, 1),
            "avg": round(decode_avg, 1),
            "max": round(decode_max, 1),
            "per_slot_avg": round(decode_avg / float(vagas), 1),
            "samples": len(amostras_decode),
        },
        "speculative_acceptance_pct": round(aceitacao_media * 100.0, 1) if aceitacao_media is not None else None,
        "speculative_acceptance_source": "+".join(sorted(fontes_aceitacao)) if fontes_aceitacao else None,
    }


def extrair_quente_linhas_de_config(caminho_cfg: str, vagas: int) -> int:
    """Lê `quente_linhas=<S>` do manifesto referenciado pelo perfil `vagas` da configuração.

    @param caminho_cfg Caminho do JSON de configuração do motor.
    @param vagas Capacidade de vagas do lote (`1`, `2` ou `4`).
    @return int Quantidade de linhas do nível quente Engram na GPU (ou `0` quando automática).
    @llmdoc Cada linha Engram ocupa `160` bytes na GPU (`ENGRAM_LARGURA_BYTES`).
    """
    try:
        cfg = json.loads(Path(caminho_cfg).read_text(encoding="utf-8"))
        perfis = cfg.get("perfis_vagas") or {}
        caminho_man = (perfis.get(str(vagas)) or {}).get("manifesto_referencia") or cfg.get("manifesto_referencia")
        if caminho_man and Path(caminho_man).is_file():
            man = json.loads(Path(caminho_man).read_text(encoding="utf-8"))
            args_man = man.get("argumentos_HOST") or man.get("argv_referencia") or []
            for item in args_man:
                s = str(item)
                if s.startswith("quente_linhas="):
                    return int(s.split("=", 1)[1])
    except Exception:
        pass
    return 0


def extrair_memoria_troca(pasta_trocas: Path, quente_linhas_fallback: int = 0) -> dict:
    """Lê os logs nativos da troca em `pasta_trocas` e extrai o uso físico real de memória de GPU/kernel durante a execução.

    @param pasta_trocas Diretório `diretorio_trocas` usado pelo `MotorReal` naquele perfil de lote.
    @param quente_linhas_fallback Quantidade de linhas Engram configurada no manifesto caso o log só traga o resumo.
    @return dict Métricas em GiB (`total_kernel_gpu_memory_gib`, `resident_weights_gib`, `session_kv_arenas_engram_gib`, etc.).
    @llmdoc `dxcore_uso_local` vem direto da consulta `IDXCoreAdapter::QueryState(AdapterMemoryBudget)` do Windows 11
            dentro de `residente_pesos.exe` e `mk395_motor.dll`, medindo toda a memória física unificada ocupada pelo
            kernel + pesos residentes + caches KV + arenas + pool Radix durante as corridas.
    """
    padrao_chave_valor = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
    dxcore_inicio_bytes = 0
    dxcore_pico_bytes = 0
    dxcore_apos_servir_bytes = 0
    global_comp_pico_bytes = 0
    bancos_pesos_bytes = 0
    logicos_sessao_bytes = 0
    livre_hip_apos_quente_bytes = 0
    quente_bytes = 0
    quente_linhas = quente_linhas_fallback
    radix_orcamento_mb = 0.0
    radix_slots = 0
    scratch_reciclado_mb = 0.0
    linhas_brutas: list[str] = []

    for arq in sorted(pasta_trocas.rglob("*")):
        if not arq.is_file():
            continue
        try:
            texto = arq.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for linha in texto.splitlines():
            s = linha.strip()
            if "MEMORIA_TROCA" in s:
                linhas_brutas.append(s)
                campos = dict(padrao_chave_valor.findall(s))
                uso_loc = int(campos.get("dxcore_uso_local", "0") or 0)
                glob_c = int(campos.get("global_comprometido", "0") or 0)
                dxcore_pico_bytes = max(dxcore_pico_bytes, uso_loc)
                global_comp_pico_bytes = max(global_comp_pico_bytes, glob_c)
                if campos.get("etapa") == "motor_inicio" and uso_loc > 0:
                    dxcore_inicio_bytes = uso_loc
                if campos.get("etapa") == "motor_apos_servir":
                    dxcore_apos_servir_bytes = max(dxcore_apos_servir_bytes, uso_loc)
            elif "MEMORIA fase=MTP_LOTE_apos_NivelQuente" in s:
                linhas_brutas.append(s)
                campos = dict(padrao_chave_valor.findall(s))
                bancos_pesos_bytes = max(bancos_pesos_bytes, int(campos.get("bancos_bytes", "0") or 0))
                logicos_sessao_bytes = max(logicos_sessao_bytes, int(campos.get("logicos", "0") or 0))
                livre_hip_apos_quente_bytes = int(campos.get("livre_bytes", "0") or 0)
            elif "serve radix_prefixo" in s:
                linhas_brutas.append(s)
                campos = dict(padrao_chave_valor.findall(s))
                radix_slots = int(campos.get("pool_alocado_slots", "0") or 0)
                radix_orcamento_mb = float(campos.get("orcamento_mb", "0.0") or 0.0)
            elif "scratch_temporario_inativo_mb=" in s:
                linhas_brutas.append(s)
                campos = dict(padrao_chave_valor.findall(s))
                scratch_reciclado_mb = float(campos.get("vram_poupada_mb", "0.0") or 0.0)
            elif "serve MTP pronto" in s:
                campos = dict(padrao_chave_valor.findall(s))
                if "quente_bytes" in campos:
                    quente_bytes = int(campos["quente_bytes"])
                if "quente_linhas" in campos:
                    quente_linhas = int(campos["quente_linhas"])
                m_s = re.search(r"\bS=(\d+)", s)
                if m_s and not quente_linhas:
                    quente_linhas = int(m_s.group(1))

    if not quente_bytes and quente_linhas > 0:
        quente_bytes = quente_linhas * 160
    pesos_efetivos_bytes = bancos_pesos_bytes or dxcore_inicio_bytes

    gib = float(1024**3)
    uso_corrida_bytes = dxcore_apos_servir_bytes or dxcore_pico_bytes
    return {
        "total_kernel_gpu_memory_gib": round(uso_corrida_bytes / gib, 2),
        "dxcore_peak_local_usage_gib": round(dxcore_pico_bytes / gib, 2),
        "windows_global_committed_gib": round(global_comp_pico_bytes / gib, 2),
        "resident_weights_gib": round(pesos_efetivos_bytes / gib, 2),
        "session_kv_arenas_engram_gib": round(logicos_sessao_bytes / gib, 2),
        "engram_hot_tier_gib": round(quente_bytes / gib, 2),
        "engram_hot_tier_rows": quente_linhas,
        "radix_prefix_pool_gib": round(radix_orcamento_mb / 1024.0, 2),
        "radix_prefix_pool_slots": radix_slots,
        "inactive_mkg1_scratch_recycled_mib": round(scratch_reciclado_mb, 1),
        "hip_reported_free_after_hot_tier_gib": round(livre_hip_apos_quente_bytes / gib, 2),
        "raw_telemetry_lines": linhas_brutas[:12],
    }


def _resumir_notas_memoria(memorias_por_modo: dict) -> str:
    """Monta a nota de memória da Seção 1 derivada dinamicamente das medições reais presentes em `memorias_por_modo`.

    @param memorias_por_modo Mapa `modo -> {lote -> telemetria_vram}` do JSON consolidado.
    @return str Bloco Markdown `> **Memory notes:** ...` fiel ao centésimo aos números da tabela acima.
    @llmdoc Evita constantes fixas que divergiriam das colunas `Total Kernel + GPU Memory` e `Resident Model Weights`.
    """
    partes = [
        "Lossless `Delta-E8M0` SMEM compression shrinks the 144 MoE scale banks by **2.88 GiB** (`δ = 0` bit-exact) in both modes"
    ]
    mem_fast = memorias_por_modo.get("fast") or {}
    mem_norm = memorias_por_modo.get("normal") or {}
    deltas_pesos = [
        round(float(mem_norm[b]["resident_weights_gib"]) - float(mem_fast[b]["resident_weights_gib"]), 2)
        for b in ("1", "2", "4")
        if b in mem_fast and b in mem_norm and mem_fast[b].get("resident_weights_gib") and mem_norm[b].get("resident_weights_gib")
    ]
    deltas_dxcore = [
        round(float(mem_norm[b]["total_kernel_gpu_memory_gib"]) - float(mem_fast[b]["total_kernel_gpu_memory_gib"]), 2)
        for b in ("1", "2", "4")
        if b in mem_fast and b in mem_norm and mem_fast[b].get("total_kernel_gpu_memory_gib") and mem_norm[b].get("total_kernel_gpu_memory_gib")
    ]
    if deltas_pesos:
        p_min, p_max = min(deltas_pesos), max(deltas_pesos)
        faixa_p = f"{p_min:.2f} GiB" if abs(p_max - p_min) < 0.005 else f"{p_min:.2f}–{p_max:.2f} GiB"
        trecho_fast = f"`--fast` (`MK395_GDN_MXFP4=6`) reduces resident dense weights by **{faixa_p}** over Normal `INT8`"
        if deltas_dxcore:
            d_min, d_max = min(deltas_dxcore), max(deltas_dxcore)
            faixa_d = f"{d_min:.2f} GiB" if abs(d_max - d_min) < 0.005 else f"{d_min:.2f}–{d_max:.2f} GiB"
            trecho_fast += f" (**{faixa_d}** less total `DXCore` unified memory in run)"
        partes.append(trecho_fast)

    scratches = [
        float(ent["inactive_mkg1_scratch_recycled_mib"])
        for mp in memorias_por_modo.values()
        if isinstance(mp, dict)
        for ent in mp.values()
        if isinstance(ent, dict) and float(ent.get("inactive_mkg1_scratch_recycled_mib") or 0.0) > 0.0
    ]
    if scratches:
        s_min, s_max = min(scratches), max(scratches)
        faixa_s = f"{s_min:.1f} MiB" if abs(s_max - s_min) < 0.05 else f"{s_min:.1f}–{s_max:.1f} MiB"
        partes.append(f"and inactive persistent scratch recycling (`scratchTempInativo`) saves **{faixa_s}** across `B=1..4` sessions")
    return "> **Memory notes:** " + ", ".join(partes) + "."


def gerar_relatorio_markdown(dados: dict, *, incluir_referencia_qwen4: bool = True) -> str:
    """Formata o dicionário completo (Normal + Fast) em Markdown limpo para `BENCHMARKS.md` (GitHub + Reddit).

    @param dados Estrutura JSON produzida por `executar_suite`.
    @param incluir_referencia_qwen4 Quando verdadeiro (padrão), inclui a seção claramente rotulada de referência de
                                    catálogo do 2º modelo (`Qwen4-35B-A3B`) ao final do relatório.
    @return str Documento Markdown completo em inglês.
    @llmdoc Apresenta uso total de memória de GPU/kernel nos modos Normal (`INT8`) e `--fast` (`MXFP4`), tabelas
            executivas e detalhadas `min / avg / max tok/s` estritamente separadas para Prefill e Decode em `B=1`,
            `B=2` e `B=4` nos contextos `0`, `4096`, `8192` e `32768`, metodologia e inventário de otimizações.
    """
    meta = dados["metadata"]
    memorias_por_modo = dados.get("memory_by_mode_and_batch") or {}
    celulas = dados["results"]

    indice = {
        (
            c.get("mode", "fast"),
            c.get("cache_mode", "cold"),
            round(float(c.get("temperature", 0.0)), 3),
            int(c["batch_size"]),
            int(c["target_context"]),
            str(c["workload_key"]),
        ): c
        for c in celulas
    }
    modos_presentes = [m for m in ("fast", "normal") if any(c.get("mode", "fast") == m for c in celulas)]
    regimes_cache_presentes = [
        cm for cm in ("cold", "warm") if any(c.get("cache_mode", "cold") == cm for c in celulas)
    ]
    temperaturas_presentes = sorted({round(float(c.get("temperature", 0.0)), 3) for c in celulas}) or [0.0]
    contextos_presentes = sorted({int(c["target_context"]) for c in celulas}) or [0, 4096, 8192, 32768]

    txt_temps = ", ".join(
        "`0.0` (greedy)" if abs(t) < 1e-9 else f"`{t:g}`" for t in temperaturas_presentes
    )
    txt_caches = " & ".join(
        "`100%` cold prefill (`cached_tokens = 0`)"
        if cm == "cold"
        else "warm `Radix` prefix reuse (`2,048`-token blocks)"
        for cm in regimes_cache_presentes
    )

    texto_os_power = re.sub(
        r",\s*(?:starting temperature\s*)?<=\s*75\s*C",
        "",
        str(meta.get("os_and_power") or ""),
    )

    linhas: list[str] = [
        "# NAPKIN Official Performance Benchmark Suite — AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2)",
        "",
        "> **Models & Modes Tested:** `Qwen3.8-Flash-Next` in **Normal Mode** (`INT8` GDN/QSA/MTP dense) and **Opt-in `--fast` Mode** (`MK395_GDN_MXFP4=6` W4A16 GDN/QSA/MTP dense), both with lossless `Delta-E8M0` SMEM MoE scale compression (`δ = 0`) and `0 B/lane` register spill  ",
        f"> **Hardware:** {meta['hardware']}  ",
        f"> **OS & Power Envelope:** {texto_os_power}  ",
        f"> **Decoding Policy:** Temperature {txt_temps}, Non-thinking (`enable_thinking = false`), {txt_caches}  ",
        f"> **Engine Commit & Date:** `{meta['commit']}` · Measured `{meta['measured_at_utc']}`",
        "",
        "---",
        "",
        "## 1. Kernel & Unified GPU Memory Usage During the Runs (`Normal` vs `--fast`)",
        "",
        "Measured live via Windows 11 `IDXCoreAdapter::QueryState(AdapterMemoryBudget)` and the native HIP allocator inside each active serving session:",
        "",
        "| Mode | Batch Profile | Slots × Max Context | Total Kernel + GPU Memory in Run (`DXCore`) | Resident Model Weights | Session KV + Arenas + Engram | Engram GPU Hot Tier | Pre-Allocated Radix Pool | Speculative Stack Active |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    descricoes_espec = {
        "1": "`DFlash2 T=8` (`γ=7`) + `Prompt Lookup` + `MTP k=3`",
        "2": "Batched `MTP k=3` (`J1/J2` HIP Graphs, `V=2`)",
        "4": "Sub-batch `MTP k=3` (`J1/J2/J3/J4` HIP Graphs + Vision Tower)",
    }
    rotulos_perfil = {
        "1": "`1 × 262,144`",
        "2": "`2 × 131,072`",
        "4": "`4 × 65,536`",
    }
    rotulos_modo_curto = {
        "fast": "**`--fast`** (`MXFP4`)",
        "normal": "**`Normal`** (`INT8`)",
    }

    for modo in ("fast", "normal"):
        mem_modo = memorias_por_modo.get(modo) or {}
        for chave_b in ("1", "2", "4"):
            if chave_b not in mem_modo:
                continue
            m = mem_modo[chave_b]
            engram_txt = (
                f"{m['engram_hot_tier_gib']:.2f} GiB ({m['engram_hot_tier_rows']:,} rows)"
                if m["engram_hot_tier_rows"]
                else f"{m['engram_hot_tier_gib']:.2f} GiB"
            )
            linhas.append(
                f"| {rotulos_modo_curto[modo]} | **`B={chave_b}`** | {rotulos_perfil.get(chave_b, '—')} | "
                f"**{m['total_kernel_gpu_memory_gib']:.2f} GiB** (peak `{m['dxcore_peak_local_usage_gib']:.2f} GiB`) | "
                f"`{m['resident_weights_gib']:.2f} GiB` | `{m['session_kv_arenas_engram_gib']:.2f} GiB` | "
                f"`{engram_txt}` | `{m['radix_prefix_pool_gib']:.2f} GiB` (`{m['radix_prefix_pool_slots']}` slots) | "
                f"{descricoes_espec.get(chave_b, '—')} |"
            )

    linhas.extend(
        [
            "",
            _resumir_notas_memoria(memorias_por_modo),
            "",
            "---",
            "",
            "## 2. Executive Summary — Cold Prefill Throughput (`avg tok/s`)",
            "",
            "Average cold prefill throughput (`tok/s`) after inference start (`100%` cold `cached_tokens = 0`, XDNA 2 NPU prefill enabled; full `min / avg / max` prefill tables are in Sections 4–9):",
            "",
        ]
    )

    colunas_resumo = [
        (1, 0), (1, 4096), (1, 8192), (1, 32768),
        (2, 0), (2, 4096), (2, 8192), (2, 32768),
        (4, 0), (4, 4096), (4, 8192), (4, 32768),
    ]
    cabecalho_resumo = (
        "| Workload | `B=1` @ `0` | `B=1` @ `4k` | `B=1` @ `8k` | `B=1` @ `32k` | "
        "`B=2` @ `0` | `B=2` @ `4k` | `B=2` @ `8k` | `B=2` @ `32k` | "
        "`B=4` @ `0` | `B=4` @ `4k` | `B=4` @ `8k` | `B=4` @ `32k` |"
    )
    separador_resumo = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    sub_pf = 1
    for modo in modos_presentes:
        for modo_cache in regimes_cache_presentes:
            for temp_v in temperaturas_presentes:
                if not any(
                    c.get("mode", "fast") == modo
                    and c.get("cache_mode", "cold") == modo_cache
                    and round(float(c.get("temperature", 0.0)), 3) == temp_v
                    for c in celulas
                ):
                    continue
                base_pf = (
                    "Opt-In `--fast` Mode (`Qwen3.8-Flash-Next-fast`, `MK395_GDN_MXFP4=6`)"
                    if modo == "fast"
                    else "Normal Mode (`Qwen3.8-Flash-Next`, Default `INT8` GDN/QSA/MTP)"
                )
                rot_pf = "Warm Radix TTFT (`avg tok/s`)" if modo_cache == "warm" else "Cold Prefill (`avg tok/s`)"
                if len(temperaturas_presentes) > 1 or abs(temp_v) > 1e-9:
                    rot_pf += f" · `T={temp_v:g}`"
                linhas.extend([f"### 2.{sub_pf} {base_pf} — {rot_pf}", "", cabecalho_resumo, separador_resumo])
                sub_pf += 1
                for carga in CARGAS_OFICIAIS:
                    celulas_linha = [f"**{carga.nome}**"]
                    for b, ctx in colunas_resumo:
                        c = indice.get((modo, modo_cache, temp_v, b, ctx, carga.chave))
                        celulas_linha.append("—" if c is None else f"**`{c['prefill_tok_s']['avg']:,.0f}`**")
                    linhas.append("| " + " | ".join(celulas_linha) + " |")
                linhas.append("")

    linhas.extend(
        [
            "---",
            "",
            "## 3. Executive Summary — Decode Throughput (`avg tok/s`)",
            "",
            "Average aggregate decode throughput (`tok/s`) after inference start (Non-thinking; full `min / avg / max` decode tables follow below):",
            "",
        ]
    )

    sub_dc = 1
    for modo in modos_presentes:
        for modo_cache in regimes_cache_presentes:
            for temp_v in temperaturas_presentes:
                if not any(
                    c.get("mode", "fast") == modo
                    and c.get("cache_mode", "cold") == modo_cache
                    and round(float(c.get("temperature", 0.0)), 3) == temp_v
                    for c in celulas
                ):
                    continue
                base_dc = (
                    "Opt-In `--fast` Mode (`Qwen3.8-Flash-Next-fast`, `MK395_GDN_MXFP4=6`)"
                    if modo == "fast"
                    else "Normal Mode (`Qwen3.8-Flash-Next`, Default `INT8` GDN/QSA/MTP)"
                )
                rot_dc = "Decode (`avg tok/s`)"
                if len(regimes_cache_presentes) > 1 or modo_cache != "cold":
                    rot_dc += f" · {'Warm Radix' if modo_cache == 'warm' else 'Cold'}"
                if len(temperaturas_presentes) > 1 or abs(temp_v) > 1e-9:
                    rot_dc += f" · `T={temp_v:g}`"
                linhas.extend([f"### 3.{sub_dc} {base_dc} — {rot_dc}", "", cabecalho_resumo, separador_resumo])
                sub_dc += 1
                for carga in CARGAS_OFICIAIS:
                    celulas_linha = [f"**{carga.nome}**"]
                    for b, ctx in colunas_resumo:
                        c = indice.get((modo, modo_cache, temp_v, b, ctx, carga.chave))
                        if c is None:
                            celulas_linha.append("—")
                        else:
                            marca_fb = "†" if int(c.get("overlap_fallback_count") or 0) > 0 else ""
                            celulas_linha.append(f"**`{c['decode_tok_s']['avg']:.1f}{marca_fb}`**")
                    linhas.append("| " + " | ".join(celulas_linha) + " |")
                linhas.append("")

    linhas.extend(["---", ""])

    secao_num = 4
    for modo in modos_presentes:
        rot_modo_titulo = (
            "Opt-In `--fast` Mode (`MK395_GDN_MXFP4=6`)"
            if modo == "fast"
            else "Normal Mode (Default `INT8` GDN/QSA/MTP)"
        )
        for modo_cache in regimes_cache_presentes:
            for temp_v in temperaturas_presentes:
                for b, perfil_str in ((1, "1 × 262,144"), (2, "2 × 131,072"), (4, "4 × 65,536")):
                    if not any(
                        c.get("mode", "fast") == modo
                        and c.get("cache_mode", "cold") == modo_cache
                        and round(float(c.get("temperature", 0.0)), 3) == temp_v
                        and c["batch_size"] == b
                        for c in celulas
                    ):
                        continue
                    num_atual = secao_num
                    secao_num += 1
                    etq = []
                    if len(regimes_cache_presentes) > 1 or modo_cache != "cold":
                        etq.append("Warm Radix" if modo_cache == "warm" else "Cold")
                    if len(temperaturas_presentes) > 1 or abs(temp_v) > 1e-9:
                        etq.append(f"T={temp_v:g}")
                    suf_sec = f" [{', '.join(etq)}]" if etq else ""
                    linhas.append(f"## {num_atual}. {rot_modo_titulo}{suf_sec} — `B={b}` (`{perfil_str}` Profile)")
                    linhas.append("")
                    desc_cache = (
                        "warm `Radix` prefix reuse (`2,048`-token checkpoints restored via D2D)"
                        if modo_cache == "warm"
                        else "`100%` cold prefill `cached_tokens = 0`"
                    )
                    if b == 1:
                        linhas.append(
                            f"Measured after inference start (`temperature = {temp_v:g}`, Non-thinking, {desc_cache}). "
                            "`B=1` activates the full **3-tier speculative cascade** (`Prompt Lookup n-gram` + `DFlash2 T=8` block-diffusion drafter + `MTP k=3`)."
                        )
                    else:
                        linhas.append(
                            f"Aggregate throughput across **{b} concurrent requests** running simultaneously (`temperature = {temp_v:g}`, Non-thinking, {desc_cache}). "
                            f"Decode `min / avg / max` is measured strictly inside the steady-state `{b}`-way concurrent overlap window."
                        )
                    if modo_cache == "warm":
                        linhas.extend(
                            [
                                "",
                                f"### {num_atual}.1 Warm Radix TTFT & Incremental Prefill Throughput (`tok/s`)",
                                "",
                                "| Context | Workload | Prompt / Cached (`tok/slot`) | Effective TTFT `avg` (`tok/s`) | New Prefill `avg` (`tok/s`) | Effective `min` / `max` (`tok/s`) | Samples |",
                                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
                            ]
                        )
                        for ctx in contextos_presentes:
                            rot_ctx = "`0` (short)" if ctx == 0 else f"`{ctx:,}`"
                            for carga in CARGAS_OFICIAIS:
                                c = indice.get((modo, modo_cache, temp_v, b, ctx, carga.chave))
                                if c is None:
                                    continue
                                pf = c["prefill_tok_s"]
                                n_pf = int(pf.get("samples") or 1)
                                cached_slot = int(c.get("cached_tokens_per_slot") or 0)
                                new_avg = float(pf.get("computed_new_avg", pf["avg"]))
                                faixa_mm = "`—` (`n=1`)" if n_pf <= 1 else f"`{pf['min']:,.1f}` / `{pf['max']:,.1f}`"
                                linhas.append(
                                    f"| {rot_ctx} | **{carga.nome}** | `{c['prompt_tokens_per_slot']:,}` / `{cached_slot:,}` | "
                                    f"**`{pf['avg']:,.1f}`** | `{new_avg:,.1f}` | {faixa_mm} | `{n_pf}` |"
                                )
                    else:
                        linhas.extend(
                            [
                                "",
                                f"### {num_atual}.1 Cold Prefill Throughput (`min / avg / max tok/s`)",
                                "",
                                "| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |",
                                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                            ]
                        )
                        for ctx in contextos_presentes:
                            rot_ctx = "`0` (short)" if ctx == 0 else f"`{ctx:,}`"
                            for carga in CARGAS_OFICIAIS:
                                c = indice.get((modo, modo_cache, temp_v, b, ctx, carga.chave))
                                if c is None:
                                    continue
                                pf = c["prefill_tok_s"]
                                n_pf = int(pf.get("samples") or 1)
                                tot_pf = int(
                                    c.get("total_prompt_tokens_per_batch") or (int(c["prompt_tokens_per_slot"]) * b)
                                )
                                txt_min = "— (`n=1`)" if n_pf <= 1 else f"`{pf['min']:,.1f}`"
                                txt_max = "— (`n=1`)" if n_pf <= 1 else f"`{pf['max']:,.1f}`"
                                linhas.append(
                                    f"| {rot_ctx} | **{carga.nome}** | `{c['prompt_tokens_per_slot']:,}` | `{tot_pf:,}` | "
                                    f"{txt_min} | **`{pf['avg']:,.1f}`** | {txt_max} | `{n_pf}` |"
                                )

                    linhas.extend(
                        [
                            "",
                            f"### {num_atual}.2 Decode Throughput (`min / avg / max tok/s`)",
                            "",
                        ]
                    )
                    if b == 1:
                        linhas.extend(
                            [
                                "| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Spec. Acceptance |",
                                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
                            ]
                        )
                    else:
                        linhas.extend(
                            [
                                "| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Per-Slot Decode `avg` | Spec. Acceptance |",
                                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                            ]
                        )
                    teve_fallback_secao = False
                    for ctx in contextos_presentes:
                        rot_ctx = "`0` (short)" if ctx == 0 else f"`{ctx:,}`"
                        for carga in CARGAS_OFICIAIS:
                            c = indice.get((modo, modo_cache, temp_v, b, ctx, carga.chave))
                            if c is None:
                                continue
                            dc = c["decode_tok_s"]
                            out_slot = int(c.get("max_output_tokens_per_slot") or 256)
                            fb_cnt = int(c.get("overlap_fallback_count") or 0)
                            marca_fb = "†" if fb_cnt > 0 else ""
                            if fb_cnt > 0:
                                teve_fallback_secao = True
                            ac = (
                                f"{c['speculative_acceptance_pct']:.1f}%"
                                if c["speculative_acceptance_pct"] is not None
                                else "—"
                            )
                            if b == 1:
                                linhas.append(
                                    f"| {rot_ctx} | **{carga.nome}** | `{out_slot:,}` | "
                                    f"`{dc['min']:.1f}` | **`{dc['avg']:.1f}`** | `{dc['max']:.1f}` | `{ac}` |"
                                )
                            else:
                                linhas.append(
                                    f"| {rot_ctx} | **{carga.nome}** | `{out_slot:,}` | "
                                    f"`{dc['min']:.1f}` | **`{dc['avg']:.1f}{marca_fb}`** | `{dc['max']:.1f}` | "
                                    f"`{dc['per_slot_avg']:.1f}` | `{ac}` |"
                                )
                    if teve_fallback_secao:
                        linhas.extend(
                            [
                                "",
                                "> `†` Partial-overlap union fallback (`--allow-partial-overlap`): at least one slot finished decoding before all slots entered concurrent decode.",
                            ]
                        )
                    linhas.extend(["", "---", ""])

    ctx_corpus = meta.get("context_corpus") if isinstance(meta.get("context_corpus"), dict) else {}
    arq_corpus = str(ctx_corpus.get("file") or "benchmarks/corpus/public_domain_scientific_prose.txt")
    pars_corpus = ctx_corpus.get("paragraphs")
    palavras_c = ctx_corpus.get("words")
    sha_c = str(ctx_corpus.get("sha256") or "")
    disj_c = bool(ctx_corpus.get("verified_disjoint_vocabulary"))
    detalhe_corpus_partes = []
    if isinstance(pars_corpus, int) and isinstance(palavras_c, int):
        detalhe_corpus_partes.append(f"`{pars_corpus:,}` pure authorial paragraphs / `{palavras_c:,}` words")
    if sha_c:
        detalhe_corpus_partes.append(f"SHA-256 `{sha_c[:12]}…`")
    detalhe_corpus_partes.append(
        "worldwide Public Domain scientific works by Albert Einstein [1920], Nikola Tesla [1892], Michael Faraday [1861], and Charles Darwin [1859]"
    )
    if disj_c:
        detalhe_corpus_partes.append(
            "runtime-verified free of `SQL`, `B-Tree`, `Write-Ahead Logging`, `ACID`, and `Java` identifiers so `Prompt Lookup` never matches background text"
        )
    regra_corpus = (
        f"4. **Authentic Public-Domain Scientific Prose Corpus & Exact Token Verification (`0`, `4,096`, `8,192`, `32,768`+):** "
        f"Contexts `>= 4,096` are padded with contiguous, unwrapped paragraphs from `{arq_corpus}` "
        f"({'; '.join(detalhe_corpus_partes)}). Every measured request asserts `inicio.tokens_prompt == target_context` fail-loud."
    )

    linhas.extend(
        [
            f"## {secao_num}. Benchmark Workload Design & Methodology",
            "",
            "### Why These 6 English Workloads?",
            "",
            "| Workload | Prompt Structure | What It Exercises in the Engine |",
            "| :--- | :--- | :--- |",
            "| **Prose** | Structured English guide on relational database B-trees, SQL query planning, WAL & ACID (`0..32,768` input tokens) | High-confidence natural English exposition; exercises `DFlash2 T=8` neural block-diffusion speculation (`γ=7`) and `MTP k=3` on canonical prose without copyable prompt templates. |",
            "| **Repetitive prose** | 24 standardized English cluster-node readiness paragraphs incrementing `Node 01..24` | High structural predictability in natural English; drives rapid `T=8` verification streaks and suffix-disambiguated `Prompt Lookup` hits once the first paragraph establishes the template. |",
            "| **Code creation** | Idiomatic Java 21 `OrderSettlementRecord` domain class (`Builder`, getters, `with*`, `equals`/`hashCode`) | Real-world structured code synthesis; predictable syntactic tokens (`public`, `return`, `Objects.requireNonNull`) accelerate speculative draft acceptance. |",
            "| **Repetitive code creation** | 30 Java JSON field decoders (`decodeField01..30`) with uniform validation & extraction | Peak code-generation throughput; exercises counter-aware suffix disambiguation in `lookup_draft.h` alongside `DFlash2 T=8` WMMA verification. |",
            "| **Code edit** | Uploaded 65-line mutable Java `CustomerSettlementAccount` class + refactoring specification | Realistic IDE/Claude Code editing workflow; base class tokens reside in context so `Prompt Lookup` + `DFlash2` copy unchanged signatures while synthesizing new `with*`/`Builder` blocks. |",
            "| **Repetitive code edit** | Uploaded 16-field Java `TelemetryFrame` class + systematic `withMetric01..16` & `validateMetric01..16` expansion | Best-case context-assisted code transformation; combines in-context structural reuse with deterministic identifier increments. |",
            "",
            "### Measurement Rules",
            "",
            "1. **Both Modes Measured on the Same Engine Commit (`Normal` & `--fast`):** Normal mode explicitly passes `gdn_mxfp4=0` (`MK395_GDN_MXFP4=0`) to both `residente_pesos.exe` and the `mk395_motor.dll` batch manifest so all GDN, QSA, and MTP dense projections run in standard `INT8`; `--fast` mode passes `gdn_mxfp4=6` (`MK395_GDN_MXFP4=6`, `W4A16` MXFP4 GDN `in_proj`/`out_proj`, QSA, and MTP dense projections, keeping GDN `b|a` gates and MTP MoE in `INT8`). Both modes run on a single clean `residente_pesos.exe` instance at a time.",
            "2. **After-Inference-Start Timing:** The GPU weight resident and the batch session (`POST /api/motor/iniciar`) are already open before timing begins (`preparo_ms = 0`). Prefill timing starts when the request enters the engine (`inicio`) and ends when the first output token is ready (`fase = gerando`); decode timing spans from the first token to completion.",
            "3. **Cold vs. Warm `Radix` Prefix Regimes (`--cache-modes cold,warm`):** In `cold` mode (default), every request prepends a unique deterministic session header at the opening of the user message (well within the first `2,048`-token Radix block) and selects a distinct passage offset so the first block hash never collides (`tokens_reaproveitados == 0` asserted fail-loud on actual `fim` reuse). In `warm` mode (`--warm-radix`, contexts `>= 2,560`), an untimed priming pass per `(mode, temperature, batch, context, workload)` cell populates the `2,048`-token Radix blocks of the shared prefix and every measured slot asserts effective `tokens_reaproveitados >= 2,048`.",
            regra_corpus,
            "5. **Genuine `min / avg / max tok/s` Without Burst, Fencepost, or Single-Sample Fabrication:**",
            "   - **Prefill:** `avg` is total prefilled tokens divided by elapsed prefill wall time; `min` and `max` are recorded across `>= 1,024`-token `B=1` (or `>= 2,048 × B`-token `B >= 2`) cold prefill progress intervals and across aggregate batch prefill trials (`tok_prefill_batch / dur_prefill_batch`). The `Samples` column shows the exact sample count `n` per cell; when a cell consists of a single aggregate batch measurement (`n = 1`), `min` and `max` are explicitly marked `— (n=1)` rather than repeating `avg` three times.",
            "   - **Decode:** Suppressed empty streaming deltas are ignored, non-empty deltas are weighted proportionally by UTF-8 byte length summing exactly to `tokens_saida - 1`, and back-to-back speculative tokens emitted by the same GPU verification step (`<= 3 ms`) are coalesced into a single step completion before partitioning into `>= 500 ms` (`>= 16 × B` tokens) step-to-step windows. For `B=2` and `B=4`, `min / avg / max` are measured strictly inside the `B`-way concurrent overlap window `[max(t_first_token), min(t_last_token)]` anchored at the first step completion `> max(t_first_token)` (eliminating in-flight step fencepost inflation and failing loud if `B`-way overlap is absent unless `--allow-partial-overlap` is requested).",
            "6. **Power & Quiet-Machine Verification:** At suite startup, the runner inspects the Windows `High performance` power plan and G-Helper `85 W` package limit live via `napkin.cli` (`--require-85w` aborts if `85 W` is not verified; temperature is not read by sensor in the Python runner). Before and immediately after every trial, `verificar_maquina_quieta` asserts zero active games (`dota2.exe`, `cs2.exe`), zero Windows `LogonUI.exe` lock screen (Modern Standby), and a single clean `residente_pesos.exe`.",
            "7. **Speculative Draft Acceptance (`Spec. Acceptance`):** Extracted directly from the native engine `stderr` per slot (`drafts_accepted / drafts_proposed`, summing `mtp verificado` `k=3` and `mtp adaptativo_t8` `T=8` steps). Under deterministic greedy decoding (`temperature = 0.0`), when the generated prefix of a task (such as refactoring an uploaded Java class header) is invariant across background context lengths, the exact integer fraction `accepted / proposed` reproduces deterministically across those cells.",
            "",
            "---",
            "",
            f"## {secao_num + 1}. Complete Optimization & Algorithm Ledger Active in This Build",
            "",
            "| Subsystem | Active Optimization / Algorithm | Physical Effect on Ryzen AI Max+ 395 (`gfx1151`) |",
            "| :--- | :--- | :--- |",
            "| **Quantization & Scale Compression** | **Normal `INT8` Dense** & **Opt-in `MK395_GDN_MXFP4=6` (`--fast`)** + **Lossless `Delta-E8M0` v2.2** SMEM MoE scale compression | Cuts dense & MoE DRAM reads while shrinking 144 MoE scale banks by **−2.88 GiB** (`δ = 0` bit-exact) via `address_space(4)` scalar K$ prefetch in SGPRs. |",
            "| **Heterogeneous NPU + iGPU Prefill** | **XDNA 2 NPU E3 Bridge (`NPU_entrada`)** + **`128×256×64` WMMA (`Occ=8`)** + **`f4_moe_grande` VOPD (`Occ=8..10`)** + **`hipExtAnyOrderLaunch` GDN overlap** | Runs NPU prefill projections concurrently with RDNA 3.5 CUs; `pularCabeca` skips `finalHC + lm_head` on intermediate chunks; adaptive `2,048`-token slicing protects concurrent decode latency. |",
            "| **3-Tier Speculative Decoding (`B=1`)** | **Counter-Aware `Prompt Lookup`** (`n`-gram suffix disambiguation) + **`DFlash2 T=8` (`γ=7`)** 5-layer MXFP4 Split-K4 block-diffusion drafter + **`MTP k=3`** | Fills `8`-token WMMA verification tiles (`verify_t8`) in a single target forward pass; fused 5-tap target capture inside `densa_hc_cima` feeds `DFlash2` with zero extra launches. |",
            "| **Multi-Slot HIP Graph Serving (`B=1..4`)** | **Pre-captured Native `HIP Graphs`** (`J1`, `J2`, `J3`, `J4` sub-batching) + **2-Plane WMMA `lm_head` Triage (`cabeca_triagem_wmma`)** + **16 KiB Sliced-LDS `qsa_selecionar` (`Occ=14`)** | Eliminates host kernel-launch overhead across ~716 compiled `gfx1151` kernels (**`0 B/lane` spill**), pruning vocabulary evaluation in 2 planes and amortizing MoE expert reads across concurrent slots. |",
            "| **Memory & Prefix Reuse** | **Shared Unified-Memory `Radix Prefix Cache`** (`2,048`-token checkpoints) + **16M/10.5M-row `Engram/PLE` GPU Hot Tier** with async CPU prewarm | Restores recurrent DeltaNet + QSA KV states in `O(1)` D2D copies (`δ = 0`) on multi-turn chats while keeping host-RAM `n`-gram lookups off the critical GPU path. |",
            "",
            "---",
            "",
        ]
    )

    prox_sec = secao_num + 2
    if incluir_referencia_qwen4:
        linhas.extend(
            [
                f"## {prox_sec}. Platform Physical Limits & Secondary Catalog Reference (`Qwen4-35B-A3B` at `85 W`)",
                "",
                "> **Static Catalog Reference Note:** The 144-cell automated JSON suite above measures the primary production model `Qwen3.8-Flash-Next`. The tables below summarize dedicated `85 W` A-B-B-A validation runs for the secondary catalog model **`Qwen4-35B-A3B`** (`models/catalog.json`, `19.7 GiB` resident GPU weights before `Delta-E8M0`), separated into Prefill and Decode tables:",
                "",
                f"### {prox_sec}.1 `Qwen4-35B-A3B` Cold Prefill & Resident Weights (Reference)",
                "",
                "| Model & Mode | Slots × Context | Resident GPU Weights (`catalog.json`) | Cold Prefill `4k` (`tok/s`) | Cold Prefill `8k` Prose / Code (`tok/s`) |",
                "| :--- | :---: | :---: | :---: | :---: |",
                "| **Qwen4-35B-A3B** (`Normal`, `INT8` GDN) | `4 × 131,072` | `19.7 GiB` | — | **`2,534` / `2,687`** (`2,551` / `2,731` @ `4×65k`) |",
                "| **Qwen4-35B-A3B-fast** (`--fast`, `gdn_mxfp4=3`) | `4 × 131,072` | `~19.6 GiB` | **`3,009`** | **`2,517` / `2,715`** |",
                "",
                f"### {prox_sec}.2 `Qwen4-35B-A3B` Decode & Radix Prefix Reuse (Reference)",
                "",
                "| Model & Mode | Slots × Context | Decode `B=1` Prose / Code (`tok/s`) | Decode `B=2` Total (`tok/s`) | Decode `B=4` Total (`tok/s`) | Radix Reuse (`B=4`, `6k`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                "| **Qwen4-35B-A3B** (`Normal`, `INT8` GDN) | `4 × 131,072` | **`58.2` / `67.2`** (up to `75.8` @ `8k`) | **`70.1`** | **`79.3`** (`87.1` @ `4×65k`) | **`6.22×`** (`4/4 δ=0`) |",
                "| **Qwen4-35B-A3B-fast** (`--fast`, `gdn_mxfp4=3`) | `4 × 131,072` | **`52.5–71.2`** (`verify −10.7%`) | **`65.4`** (`verify −7.0%`) | **`82.9`** (`verify −4.2%`) | `4/4 δ=0` |",
                "",
                "- **Effective LPDDR5X-8000 Bandwidth at `85 W`:** `~192–212 GB/s` sustained across the unified memory fabric.",
                "- **Cold Boot / Resident Weight Load:** `~31–33 s` for `Qwen3.8-Flash-Next` (`~3.1 GB/s` streaming safetensors read + lossless `Delta-E8M0` GPU scale compression).",
                "- **Windows Modern Standby Warning:** Locking the Windows 11 desktop session drops GPU throughput by `~3.7×` while keeping processes healthy; keep the desktop session unlocked during benchmarks.",
                "",
                "---",
                "",
            ]
        )
        prox_sec += 1

    linhas.extend(
        [
            f"## {prox_sec}. Reproducing the Official Suite",
            "",
            "```powershell",
            "# Run both --fast and Normal modes (144 cells total: 2 modes x 3 batch sizes x 4 contexts x 6 workloads):",
            "python -u benchmarks\\run_benchmarks.py --modes fast,normal --manage-http-8080 --restore-production `",
            "  --output-json benchmarks\\results_ryzen_ai_max_395_85w.json `",
            "  --output-markdown BENCHMARKS.md",
            "",
            "# Compare Cold Prefill vs Warm Radix Prefix Reuse at greedy T=0.0:",
            "python -u benchmarks\\run_benchmarks.py --modes fast --cache-modes cold,warm `",
            "  --contexts 4096,8192,32768 --manage-http-8080 --restore-production `",
            "  --output-json benchmarks\\results_radix_sweep.json `",
            "  --output-markdown benchmarks\\BENCHMARKS_RADIX.md",
            "",
            "# Re-render BENCHMARKS.md on CPU from an existing JSON run without touching the GPU:",
            "python benchmarks\\run_benchmarks.py --render-only `",
            "  --output-json benchmarks\\results_ryzen_ai_max_395_85w.json `",
            "  --output-markdown BENCHMARKS.md",
            "```",
            "",
        ]
    )
    return "\n".join(linhas)


def salvar_consolidado(
    args: argparse.Namespace,
    commit_atual: str,
    modelos_por_modo: dict[str, str],
    memoria_por_modo_e_lote: dict[str, dict],
    resultados: list[dict],
    cargas: list[CargaBenchmark],
    duracao_s: float,
    restauracao_http: dict | None,
    *,
    verificacao_hw: dict | None = None,
    assinatura_execucao: dict | None = None,
    info_corpus: dict | None = None,
    gravar_markdown: bool = False,
) -> dict:
    """Persiste em disco o JSON consolidado (e o Markdown uma única vez quando `gravar_markdown=True`).

    @param args Argumentos da CLI.
    @param commit_atual Hash curto do commit medido.
    @param modelos_por_modo Mapa `modo -> id_modelo`.
    @param memoria_por_modo_e_lote Mapa `modo -> {lote -> telemetria_vram}`.
    @param resultados Lista acumulada de células medidas.
    @param cargas Cargas oficiais incluídas.
    @param duracao_s Tempo total decorrido em segundos.
    @param restauracao_http Resumo da restauração do HTTP `:8080` ao final, ou `None` durante o andamento.
    @param verificacao_hw Telemetria verificada de energia/memória retornada por `verificar_energia_e_hardware`.
    @param assinatura_execucao Assinatura imutável dos binários e orçamentos de tokens para validação de `--resume`.
    @param info_corpus Metadados do corpus de Domínio Público (`path`, `sha256`, `paragraphs`, `words`).
    @param gravar_markdown Quando verdadeiro, renderiza e grava `--output-markdown` atomicamente.
    @return dict Estrutura consolidada gravada.
    @llmdoc Chamada a cada célula concluída com `gravar_markdown=False` para salvar progresso incremental atômico no JSON
            e uma única vez ao encerramento com `gravar_markdown=True` (evitando gravação duplicada do Markdown).
    """
    temperaturas_cfg = sorted({round(float(c.get("temperature", 0.0)), 3) for c in resultados}) or [0.0]
    caches_cfg = [cm for cm in ("cold", "warm") if any(c.get("cache_mode", "cold") == cm for c in resultados)] or ["cold"]
    resumo_os = (
        str(verificacao_hw["os_and_power_summary"])
        if isinstance(verificacao_hw, dict) and verificacao_hw.get("os_and_power_summary")
        else "Windows 11 (power sensor unverified; target envelope 85 W SPL=sPPT=fPPT), unlocked session"
    )
    consolidado = {
        "metadata": {
            "suite_version": "1.3",
            "models_by_mode": modelos_por_modo,
            "commit": commit_atual,
            "hardware": (
                "AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151 Radeon 8060S 40 RDNA 3.5 CUs + "
                "XDNA 2 NPU, 128 GB unified LPDDR5X-8000, 64 GB assigned to iGPU)"
            ),
            "os_and_power": resumo_os,
            "hardware_verification": verificacao_hw or {},
            "context_corpus": info_corpus or {},
            "run_signature": assinatura_execucao or {},
            "decoding_mode": {
                "temperature": temperaturas_cfg[0] if len(temperaturas_cfg) == 1 else temperaturas_cfg,
                "temperatures": temperaturas_cfg,
                "cache_modes": caches_cfg,
                "sampling": "greedy (argmax)",
                "enable_thinking": False,
                "cold_prefill_enforced": caches_cfg == ["cold"],
            },
            "elapsed_seconds": round(duracao_s, 1),
            "measured_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "http_8080_restored": restauracao_http,
        },
        "memory_by_mode_and_batch": memoria_por_modo_e_lote,
        "workloads": [
            {
                "key": c.chave,
                "name": c.nome,
                "category": c.categoria,
                "description": c.descricao,
            }
            for c in cargas
        ],
        "results": resultados,
    }
    if args.output_json:
        gravar_texto_atomico(
            Path(args.output_json),
            json.dumps(consolidado, indent=2, ensure_ascii=False) + "\n",
        )
    if args.output_markdown and gravar_markdown:
        gravar_texto_atomico(
            Path(args.output_markdown),
            gerar_relatorio_markdown(
                consolidado,
                incluir_referencia_qwen4=not bool(getattr(args, "no_qwen4_reference", False)),
            ),
        )
    return consolidado


def _resolver_temperaturas_cli(args: argparse.Namespace) -> list[float]:
    """Valida e normaliza a temperatura pedida via `--temperatures` ou `--temperature` para o motor nativo.

    @param args Argumentos analisados da CLI.
    @return list[float] `[0.0]` (decodificação determinística greedy `argmax`).
    @throws ValueError Se qualquer temperatura estiver fora de `[0.0, 2.0]` ou for diferente de `0.0` (já que
                       `MotorReal` em `serve_lote` executa apenas `argmax` determinístico e rotular células com `T > 0`
                       publicaria execuções greedy como amostragem estocástica).
    @llmdoc Mantém `0.0` como padrão único e falha alto em valores não-zero.
    """
    brutas = (
        [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]
        if getattr(args, "temperatures", "")
        else [float(args.temperature)]
    )
    vistas: list[float] = []
    for t in brutas:
        if not (0.0 <= t <= 2.0):
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got: {t!r}")
        if abs(t) > 1e-9:
            raise ValueError(
                f"Non-zero temperature ({t:g}) is not supported by the official MotorReal native benchmark runner: "
                "serve_lote executes deterministic greedy (argmax) decoding, so non-zero labels would misreport greedy runs."
            )
        t_arred = round(t, 3)
        if t_arred not in vistas:
            vistas.append(t_arred)
    return vistas or [0.0]


def _resolver_regimes_cache_cli(args: argparse.Namespace) -> list[str]:
    """Valida e normaliza a lista de regimes de cache Radix (`cold`, `warm`) a partir da CLI.

    @param args Argumentos analisados da CLI.
    @return list[str] Lista ordenada contendo `'cold'`, `'warm'` ou ambos.
    @throws ValueError Se algum regime informado não for `'cold'` nem `'warm'`.
    @llmdoc `--warm-radix` isolado seleciona `['warm']`; combinado a `--cache-modes`, garante `'warm'` incluído.
    """
    texto_cm = str(getattr(args, "cache_modes", "") or "").strip()
    if getattr(args, "warm_radix", False) and (not texto_cm or texto_cm == "cold"):
        regimes = ["warm"]
    else:
        regimes = [m.strip().lower() for m in (texto_cm or "cold").split(",") if m.strip()]
        if getattr(args, "warm_radix", False) and "warm" not in regimes:
            regimes.append("warm")
    for cm in regimes:
        if cm not in ("cold", "warm"):
            raise ValueError(f"Unsupported cache mode {cm!r}; use 'cold', 'warm', or 'cold,warm'")
    return regimes or ["cold"]


def validar_assinatura_resume(existente: dict, commit_atual: str, assinatura_atual: dict) -> None:
    """Confere fail-loud se o JSON existente em `--resume` pertence ao mesmo commit, binários, corpus e orçamentos de saída.

    @param existente Dicionário carregado de `--output-json`.
    @param commit_atual Hash curto do commit resolvido para a corrida atual.
    @param assinatura_atual Assinatura atual (`motor_dll`, `resident_exe_sha256`, `hsaco`, `weights_dir`, `corpus_sha256`, `max_tokens*`).
    @return None
    @throws RuntimeError Se qualquer campo estrutural divergir entre o arquivo retomado e a configuração atual.
    @llmdoc Impede mesclar células de builds, DLLs, corpus ou limites `max_tokens` distintos num mesmo relatório oficial.
    """
    meta_ant = existente.get("metadata") or {}
    commit_ant = str(meta_ant.get("commit") or "")
    if commit_ant and commit_ant != commit_atual:
        raise RuntimeError(
            f"--resume refused: existing JSON was measured on commit {commit_ant!r}, current commit is {commit_atual!r}."
        )
    ass_ant = meta_ant.get("run_signature")
    if isinstance(ass_ant, dict) and ass_ant:
        for ch_caminho in ("motor_dll", "hsaco", "weights_dir"):
            v_ant = str(ass_ant.get(ch_caminho) or "")
            v_atu = str(assinatura_atual.get(ch_caminho) or "")
            if v_ant and v_atu and os.path.normcase(v_ant) != os.path.normcase(v_atu):
                raise RuntimeError(
                    f"--resume refused: {ch_caminho} changed from {v_ant!r} to {v_atu!r}."
                )
        for ch_exata in (
            "resident_exe_sha256",
            "corpus_sha256",
            "max_tokens",
            "max_tokens_32k_b2",
            "max_tokens_32k_b4",
        ):
            if ch_exata in ass_ant and ass_ant[ch_exata] != assinatura_atual.get(ch_exata):
                raise RuntimeError(
                    f"--resume refused: {ch_exata} changed from {ass_ant[ch_exata]!r} to {assinatura_atual.get(ch_exata)!r}."
                )
    else:
        for cel in existente.get("results") or []:
            b_cel = int(cel.get("batch_size", 1))
            ctx_cel = int(cel.get("target_context", 0))
            out_cel = int(cel.get("max_output_tokens_per_slot") or 0)
            esperado_out = (
                assinatura_atual["max_tokens"]
                if (b_cel == 1 or ctx_cel < 32768)
                else (assinatura_atual["max_tokens_32k_b2"] if b_cel == 2 else assinatura_atual["max_tokens_32k_b4"])
            )
            if out_cel and out_cel != int(esperado_out):
                raise RuntimeError(
                    f"--resume refused: legacy cell B={b_cel} ctx={ctx_cel} used max_output_tokens_per_slot={out_cel}, "
                    f"current CLI expects {esperado_out}."
                )


def executar_suite(args: argparse.Namespace) -> dict:
    """Coordena a execução completa da suíte oficial nos modos (`fast`, `normal`), regimes Radix, temperaturas e lotes.

    @param args Argumentos validados da CLI.
    @return dict Estrutura JSON completa com metadados, telemetria de memória por modo/lote e resultados das células.
    @llmdoc Mantém `PosseWindows(NOME_PEDIDO)` durante toda a corrida (inclusive durante a parada/subida do bind `:8080`)
            e garante no bloco `finally` que, quando `--restore-production` está ativo, a produção `B41439RMP26FASTR102`
            volte no ar com seus binários originais e 1 residente `--fast`.
    """
    verificar_maquina_quieta(exigir_um_residente=False)
    verificacao_hw = verificar_energia_e_hardware(exigir_85w=bool(getattr(args, "require_85w", False)))
    paragrafos_pd, sha_corpus, palavras_corpus, vocab_disjunto = carregar_paragrafos_dominio_publico()
    info_corpus = {
        "file": "benchmarks/corpus/public_domain_scientific_prose.txt",
        "sha256": sha_corpus,
        "paragraphs": len(paragrafos_pd),
        "words": palavras_corpus,
        "verified_disjoint_vocabulary": vocab_disjunto,
    }

    modos = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modos:
        if m not in ("fast", "normal"):
            raise ValueError(f"Unsupported mode {m!r}; use 'fast', 'normal' or 'fast,normal'")

    regimes_cache = _resolver_regimes_cache_cli(args)
    temperaturas = _resolver_temperaturas_cli(args)
    lotes = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    contextos = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    if "warm" in regimes_cache:
        contextos_curtos_invalidos = [c for c in contextos if 0 < c < CONTEXTO_MINIMO_WARM_RADIX]
        if contextos_curtos_invalidos:
            raise ValueError(
                f"Warm Radix mode requires positive target contexts >= {CONTEXTO_MINIMO_WARM_RADIX} tokens "
                f"(2,048-token Radix block + task suffix margin); unsupported short contexts: {contextos_curtos_invalidos}"
            )
        if not any(ctx >= CONTEXTO_MINIMO_WARM_RADIX for ctx in contextos):
            raise ValueError(
                f"Warm Radix mode (--cache-modes warm / --warm-radix) requires at least one target context >= "
                f"{CONTEXTO_MINIMO_WARM_RADIX} tokens in --contexts, got: {contextos}"
            )
    chaves_cargas = [x.strip() for x in args.workloads.split(",") if x.strip()] if args.workloads else [c.chave for c in CARGAS_OFICIAIS]
    cargas = [c for c in CARGAS_OFICIAIS if c.chave in chaves_cargas]
    if not cargas:
        raise ValueError(f"No matching workloads for --workloads={args.workloads!r}")

    mapa_configs = {
        1: args.config_b1,
        2: args.config_b2,
        4: args.config_b4,
    }
    for b in lotes:
        if b not in mapa_configs:
            raise ValueError(f"Unsupported batch size {b}; supported: 1, 2, 4")
        if not Path(mapa_configs[b]).is_file():
            raise FileNotFoundError(f"Engine config for B={b} not found: {mapa_configs[b]}")

    cfg_b4_obj = json.loads(Path(args.config_b4).read_text(encoding="utf-8"))
    motor_dll_ativa = str(cfg_b4_obj["motor_dll"])
    caminho_compartilhado = Path(str(cfg_b4_obj.get("compartilhado") or COMPARTILHADO_PADRAO))
    commit_atual = args.commit or extrair_commit_de_config(args.config_b4)
    bins_res = resolver_binarios_residente(args, motor_dll_ativa, caminho_compartilhado)
    assinatura_execucao = {
        "commit": commit_atual,
        "motor_dll": motor_dll_ativa,
        "resident_exe": bins_res["bench_resident_exe"],
        "resident_exe_sha256": hashlib.sha256(Path(bins_res["bench_resident_exe"]).read_bytes()).hexdigest(),
        "hsaco": bins_res["bench_hsaco"],
        "weights_dir": bins_res["bench_weights_dir"],
        "corpus_sha256": sha_corpus,
        "max_tokens": int(args.max_tokens),
        "max_tokens_32k_b2": int(args.max_tokens_32k_b2),
        "max_tokens_32k_b4": int(args.max_tokens_32k_b4),
    }

    resultados: list[dict] = []
    memoria_por_modo_e_lote: dict[str, dict] = {}
    modelos_por_modo: dict[str, str] = {}
    duracao_anterior_s = 0.0

    if args.resume and args.output_json and Path(args.output_json).is_file():
        existente = json.loads(Path(args.output_json).read_text(encoding="utf-8"))
        validar_assinatura_resume(existente, commit_atual, assinatura_execucao)
        resultados = list(existente.get("results") or [])
        memoria_por_modo_e_lote = dict(existente.get("memory_by_mode_and_batch") or {})
        for _, mem_lotes in memoria_por_modo_e_lote.items():
            for ch_b, entrada_mem in mem_lotes.items():
                b_int = int(ch_b)
                if not entrada_mem.get("resident_weights_gib"):
                    for ln in entrada_mem.get("raw_telemetry_lines") or []:
                        if "etapa=motor_inicio" in ln:
                            m_dx = re.search(r"dxcore_uso_local=(\d+)", ln)
                            if m_dx:
                                entrada_mem["resident_weights_gib"] = round(int(m_dx.group(1)) / float(1024**3), 2)
                                break
                if not entrada_mem.get("engram_hot_tier_rows") and b_int in mapa_configs:
                    ql = extrair_quente_linhas_de_config(mapa_configs[b_int], b_int)
                    if ql > 0:
                        entrada_mem["engram_hot_tier_rows"] = ql
                        entrada_mem["engram_hot_tier_gib"] = round((ql * 160) / float(1024**3), 2)
        modelos_por_modo = dict((existente.get("metadata") or {}).get("models_by_mode") or {})
        duracao_anterior_s = float((existente.get("metadata") or {}).get("elapsed_seconds") or 0.0)
        print(f"[BENCH] Resuming from {args.output_json}: {len(resultados)} existing cells loaded.", flush=True)

    chaves_concluidas = {
        (
            c.get("mode", "fast"),
            c.get("cache_mode", "cold"),
            round(float(c.get("temperature", 0.0)), 3),
            int(c["batch_size"]),
            int(c["target_context"]),
            str(c["workload_key"]),
        )
        for c in resultados
    }

    posse = PosseWindows(NOME_PEDIDO)
    if not posse.tentar():
        raise RuntimeError("Could not acquire GPU bench lock (PosseWindows): another benchmark/queue holds it")
    posse_retida = True

    def soltar_posse_uma_vez() -> None:
        """Libera `PosseWindows` exatamente uma vez, evitando dupla liberação quando antecipada por `restaurar_http_8080`.

        @return None
        @llmdoc Invocada após o bind da porta `:8080` e `/health == 200` do novo servidor, ou no `finally` externo.
        """
        nonlocal posse_retida
        if posse_retida:
            posse_retida = False
            posse.soltar()

    pasta_temp = Path(args.temp_dir)
    t_suite_ini = time.perf_counter()
    restauracao_http = None
    erro_principal: BaseException | None = None
    erro_limpeza: BaseException | None = None

    try:
        if pasta_temp.exists():
            shutil.rmtree(pasta_temp, ignore_errors=True)
        pasta_temp.mkdir(parents=True, exist_ok=True)

        if args.manage_http_8080:
            ceder_e_parar_http_8080()

        for modo in modos:
            pendentes_modo = [
                (cm, temp_v, b, ctx, carga)
                for cm in regimes_cache
                for temp_v in temperaturas
                for b in lotes
                for ctx in contextos
                if not (cm == "warm" and ctx < CONTEXTO_MINIMO_WARM_RADIX)
                for carga in cargas
                if (modo, cm, temp_v, b, ctx, carga.chave) not in chaves_concluidas
            ]
            if not pendentes_modo:
                print(f"[BENCH] All requested cells for mode={modo.upper()} already completed; skipping.", flush=True)
                continue

            garantir_residente_modo(
                modo=modo,
                caminho_compartilhado=caminho_compartilhado,
                motor_dll=motor_dll_ativa,
                residente_exe=bins_res["bench_resident_exe"],
                hsaco=bins_res["bench_hsaco"],
                pesos=bins_res["bench_weights_dir"],
                gerenciar_http_8080=bool(args.manage_http_8080),
                caminho_plano=bins_res["prod_plan_path"],
            )
            memoria_por_modo_e_lote.setdefault(modo, {})

            for b in lotes:
                pendentes_b = [
                    (cm, temp_v, ctx, carga)
                    for cm in regimes_cache
                    for temp_v in temperaturas
                    for ctx in contextos
                    if not (cm == "warm" and ctx < CONTEXTO_MINIMO_WARM_RADIX)
                    for carga in cargas
                    if (modo, cm, temp_v, b, ctx, carga.chave) not in chaves_concluidas
                ]
                if not pendentes_b:
                    continue

                verificar_maquina_quieta(exigir_um_residente=True)
                pasta_trocas_b = pasta_temp / f"trocas_{modo}_b{b}"
                cfg_temp = preparar_config_benchmark(mapa_configs[b], modo, pasta_trocas_b)
                print(f"\n[BENCH] Opening mode={modo.upper()} B={b} engine session ...", flush=True)
                t_abertura = time.perf_counter()
                motor = criar_motor("real", b, configuracao=str(cfg_temp))
                try:
                    recibo_ini = motor.iniciar_motor()
                    if recibo_ini.get("fase") != "ready":
                        raise RuntimeError(f"Engine failed to start for mode={modo} B={b}: {recibo_ini}")
                    est_motor = motor.estado()
                    modelo_id = str(est_motor.get("modelo_nome") or est_motor.get("modelo") or "Qwen3.8-Flash-Next")
                    modelos_por_modo[modo] = modelo_id
                    print(
                        f"[BENCH] mode={modo.upper()} B={b} ready in {time.perf_counter() - t_abertura:.2f}s "
                        f"(model={modelo_id}, max_context={est_motor.get('contexto_max')})",
                        flush=True,
                    )

                    ped_warmup = {
                        "id": f"warmup_{modo}_b{b}",
                        "sistema": "Reply directly.",
                        "mensagens": [{"papel": "user", "conteudo": f"[Warmup-{modo}-B{b}] Write two sentences about orbital mechanics."}],
                        "max_tokens": 24,
                        "temperatura": 0.0,
                        "parar": [],
                        "variaveis_template": {"enable_thinking": False},
                    }
                    rodar_fluxo_vaga(motor, ped_warmup)

                    for modo_cache in regimes_cache:
                        for temp_v in temperaturas:
                            for ctx in contextos:
                                if modo_cache == "warm" and ctx < CONTEXTO_MINIMO_WARM_RADIX:
                                    continue
                                verificar_maquina_quieta(exigir_um_residente=True)
                                if b == 1:
                                    max_tok = args.max_tokens
                                    reps = 2 if ctx in (0, 4096, 8192) else 1
                                elif b == 2:
                                    max_tok = args.max_tokens_32k_b2 if ctx >= 32768 else args.max_tokens
                                    reps = 2 if ctx == 0 else 1
                                else:
                                    max_tok = args.max_tokens_32k_b4 if ctx >= 32768 else args.max_tokens
                                    reps = 2 if ctx == 0 else 1

                                for carga in cargas:
                                    chave_cel = (modo, modo_cache, temp_v, b, ctx, carga.chave)
                                    if chave_cel in chaves_concluidas:
                                        continue
                                    t_cel = time.perf_counter()
                                    celula = executar_celula(
                                        motor,
                                        modo,
                                        b,
                                        ctx,
                                        carga,
                                        max_tok,
                                        reps,
                                        temperatura=temp_v,
                                        modo_cache=modo_cache,
                                        permitir_sobreposicao_parcial=bool(args.allow_partial_overlap),
                                    )
                                    resultados.append(celula)
                                    chaves_concluidas.add(chave_cel)
                                    pf = celula["prefill_tok_s"]
                                    dc = celula["decode_tok_s"]
                                    info_reuso = (
                                        f" cached={celula['cached_tokens_per_slot']}"
                                        if modo_cache == "warm"
                                        else ""
                                    )
                                    print(
                                        f"  [{modo.upper():6s} {modo_cache.upper():4s} T={temp_v:0.2f} B={b} ctx={ctx:5d} {carga.nome:24s}] "
                                        f"prefill={pf['min']:6.1f}/{pf['avg']:6.1f}/{pf['max']:6.1f} tok/s{info_reuso} | "
                                        f"decode={dc['min']:5.1f}/{dc['avg']:5.1f}/{dc['max']:5.1f} tok/s "
                                        f"(accept={celula['speculative_acceptance_pct']}%, overlap={celula['steady_state_overlap_s']:.2f}s) "
                                        f"[{time.perf_counter() - t_cel:.1f}s]",
                                        flush=True,
                                    )
                                    salvar_consolidado(
                                        args,
                                        commit_atual,
                                        modelos_por_modo,
                                        memoria_por_modo_e_lote,
                                        resultados,
                                        cargas,
                                        duracao_anterior_s + (time.perf_counter() - t_suite_ini),
                                        None,
                                        verificacao_hw=verificacao_hw,
                                        assinatura_execucao=assinatura_execucao,
                                        info_corpus=info_corpus,
                                        gravar_markdown=False,
                                    )
                finally:
                    motor.desligar()

                memoria_por_modo_e_lote[modo][str(b)] = extrair_memoria_troca(
                    pasta_trocas_b,
                    quente_linhas_fallback=extrair_quente_linhas_de_config(mapa_configs[b], b),
                )
                mem_b = memoria_por_modo_e_lote[modo][str(b)]
                print(
                    f"[BENCH] mode={modo.upper()} B={b} kernel/GPU memory: "
                    f"DXCore={mem_b['total_kernel_gpu_memory_gib']:.2f} GiB "
                    f"(weights={mem_b['resident_weights_gib']:.2f} GiB, "
                    f"session={mem_b['session_kv_arenas_engram_gib']:.2f} GiB)",
                    flush=True,
                )
                salvar_consolidado(
                    args,
                    commit_atual,
                    modelos_por_modo,
                    memoria_por_modo_e_lote,
                    resultados,
                    cargas,
                    duracao_anterior_s + (time.perf_counter() - t_suite_ini),
                    None,
                    verificacao_hw=verificacao_hw,
                    assinatura_execucao=assinatura_execucao,
                    info_corpus=info_corpus,
                    gravar_markdown=False,
                )

    except BaseException as exc_suite:
        erro_principal = exc_suite
        raise
    finally:
        try:
            shutil.rmtree(pasta_temp, ignore_errors=True)
            if args.restore_production:
                try:
                    garantir_residente_modo(
                        modo="fast",
                        caminho_compartilhado=caminho_compartilhado,
                        motor_dll=bins_res["prod_motor_dll"],
                        residente_exe=bins_res["prod_resident_exe"],
                        hsaco=bins_res["prod_hsaco"],
                        pesos=bins_res["prod_weights_dir"],
                        gerenciar_http_8080=True,
                        caminho_plano=bins_res["prod_plan_path"],
                    )
                except BaseException as exc_res:
                    if erro_principal is not None:
                        print(f"[BENCH][ERROR] Resident restoration failed after suite error: {exc_res}", file=sys.stderr, flush=True)
                        erro_principal.add_note(f"Production resident restoration also failed: {exc_res!r}")
                    else:
                        erro_limpeza = exc_res

                if erro_limpeza is None:
                    try:
                        restauracao_http = restaurar_http_8080(
                            args.config_b4,
                            liberar_posse=soltar_posse_uma_vez,
                            python_exe=args.python_exe,
                        )
                        print(f"[BENCH] Production HTTP :8080 restored and validated: {restauracao_http}", flush=True)
                    except BaseException as exc_http:
                        if erro_principal is not None:
                            print(f"[BENCH][ERROR] HTTP :8080 restoration failed after suite error: {exc_http}", file=sys.stderr, flush=True)
                            erro_principal.add_note(f"Production HTTP :8080 restoration also failed: {exc_http!r}")
                        else:
                            erro_limpeza = exc_http
        finally:
            soltar_posse_uma_vez()

        if erro_principal is None and erro_limpeza is not None:
            raise erro_limpeza

    estado_restauracao = (
        restauracao_http
        if restauracao_http is not None
        else ({"status": "not_requested"} if not args.restore_production else {"status": "failed"})
    )
    consolidado = salvar_consolidado(
        args,
        commit_atual,
        modelos_por_modo,
        memoria_por_modo_e_lote,
        resultados,
        cargas,
        duracao_anterior_s + (time.perf_counter() - t_suite_ini),
        estado_restauracao,
        verificacao_hw=verificacao_hw,
        assinatura_execucao=assinatura_execucao,
        info_corpus=info_corpus,
        gravar_markdown=True,
    )
    if args.output_markdown:
        print(f"[BENCH] Markdown report written to {Path(args.output_markdown)}", flush=True)
    return consolidado


def construir_parser() -> argparse.ArgumentParser:
    """Monta o parser de linha de comando em inglês da suíte oficial de benchmarks.

    @return argparse.ArgumentParser Parser configurado.
    @llmdoc Opções públicas em inglês alinhadas a `napkin/cli.py`, sem caminhos de usuário fixos.
    """
    parser = argparse.ArgumentParser(
        description="Run the official NAPKIN English performance benchmark suite in Normal (INT8) and --fast (MXFP4) modes."
    )
    parser.add_argument(
        "--modes",
        default="fast,normal",
        help="Comma-separated engine weight modes to benchmark: fast, normal, or fast,normal (default: fast,normal).",
    )
    parser.add_argument("--config-b1", default=CONFIG_PADRAO_B1, help="Base engine config JSON for B=1 (1x262,144).")
    parser.add_argument("--config-b2", default=CONFIG_PADRAO_B2, help="Base engine config JSON for B=2 (2x131,072).")
    parser.add_argument("--config-b4", default=CONFIG_PADRAO_B4, help="Base engine config JSON for B=4 (4x65,536).")
    parser.add_argument(
        "--resident-exe",
        default="",
        help="Optional path to residente_pesos.exe (auto-resolved from active compartilhado.json / catalog if omitted).",
    )
    parser.add_argument(
        "--hsaco",
        default="",
        help="Optional path to persistente.hsaco (auto-resolved from active compartilhado.json / catalog if omitted).",
    )
    parser.add_argument(
        "--weights-dir",
        default="",
        help="Optional path to model weights directory (auto-resolved from compartilhado.json / NAPKIN_BENCH_ROOT if omitted).",
    )
    parser.add_argument(
        "--python-exe",
        default="",
        help="Optional Windows Python executable used to respawn napkin.server on --restore-production (default: sys.executable).",
    )
    parser.add_argument("--batches", default="1,2,4", help="Comma-separated batch sizes to run (default: 1,2,4).")
    parser.add_argument(
        "--contexts",
        default="0,4096,8192,32768",
        help="Comma-separated target prompt contexts per slot (default: 0,4096,8192,32768).",
    )
    parser.add_argument(
        "--workloads",
        default="",
        help="Optional comma-separated subset of workload keys (default: all 6 official workloads).",
    )
    parser.add_argument(
        "--commit",
        default="",
        help="Optional engine commit short SHA to record in metadata (auto-detected from DLL folder if omitted).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Decoding temperature (must be 0.0 for MotorReal native greedy argmax decoding; default: 0.0).",
    )
    parser.add_argument(
        "--temperatures",
        default="",
        help="Optional temperature list (only '0.0' is accepted while native serve_lote is deterministic greedy).",
    )
    parser.add_argument(
        "--cache-modes",
        default="cold",
        help="Comma-separated Radix prefix cache regimes: cold, warm, or cold,warm (default: cold).",
    )
    parser.add_argument(
        "--warm-radix",
        action="store_true",
        help="Enable warm Radix prefix-cache benchmarking (2,048-token checkpointed blocks pre-primed before timing).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Output token budget per slot for contexts <= 8,192 and B=1 (default: 256).",
    )
    parser.add_argument(
        "--max-tokens-32k-b2",
        type=int,
        default=640,
        help="Output token budget per slot for B=2 @ >= 32,768 to sustain steady-state 2-way decode overlap (default: 640).",
    )
    parser.add_argument(
        "--max-tokens-32k-b4",
        type=int,
        default=896,
        help="Output token budget per slot for B=4 @ >= 32,768 to sustain steady-state 4-way decode overlap (default: 896).",
    )
    parser.add_argument(
        "--allow-partial-overlap",
        action="store_true",
        help="Allow annotated union-window fallback if a B>=2 cell lacks full B-way concurrent decode overlap.",
    )
    parser.add_argument(
        "--require-85w",
        action="store_true",
        help="Abort if Windows High performance plan + 85 W G-Helper package limit cannot be verified live.",
    )
    parser.add_argument(
        "--no-qwen4-reference",
        action="store_true",
        help="Omit the static Qwen4-35B-A3B secondary catalog reference section from the rendered Markdown report.",
    )
    parser.add_argument(
        "--temp-dir",
        default=os.path.join(RAIZ_MK395_PADRAO, r"build\_tmp_napkin_official_bench"),
        help="Temporary directory for isolated exchange telemetry logs (cleaned on exit).",
    )
    parser.add_argument(
        "--manage-http-8080",
        action="store_true",
        help="Yield and stop HTTP :8080 before benchmarking.",
    )
    parser.add_argument(
        "--restore-production",
        action="store_true",
        help="Ensure the --fast production resident and HTTP :8080 (B41439RMP26FASTR102) are restored and validated on exit.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --output-json, skipping already-measured (mode, batch, context, workload) cells.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Re-render --output-markdown from an existing --output-json file on CPU without touching the GPU.",
    )
    parser.add_argument("--output-json", default="", help="Path to write full raw JSON benchmark results.")
    parser.add_argument("--output-markdown", default="", help="Path to write formatted Markdown benchmark tables.")
    return parser


def main() -> int:
    """Ponto de entrada CLI da suíte oficial de benchmarks do NAPKIN.

    @return int Código de saída (`0` em sucesso).
    @llmdoc Falha de forma explícita (código != 0) em qualquer violação de paridade, jogo ativo ou erro de sessão.
    """
    parser = construir_parser()
    args = parser.parse_args()
    if args.render_only:
        if not args.output_json or not Path(args.output_json).is_file():
            raise FileNotFoundError(f"--render-only requires an existing --output-json file: {args.output_json!r}")
        if not args.output_markdown:
            raise ValueError("--render-only requires --output-markdown")
        consolidado = json.loads(Path(args.output_json).read_text(encoding="utf-8"))
        caminho_md = Path(args.output_markdown)
        gravar_texto_atomico(
            caminho_md,
            gerar_relatorio_markdown(
                consolidado,
                incluir_referencia_qwen4=not bool(getattr(args, "no_qwen4_reference", False)),
            ),
        )
        print(f"[BENCH] Markdown report rendered from {args.output_json} -> {caminho_md}", flush=True)
        return 0
    executar_suite(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
