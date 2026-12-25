"""Official NAPKIN 144-cell benchmark report (Normal INT8 & Fast MXFP4) for AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2).

Responsabilidades:
- guardar as 6 cargas oficiais em inglês da rodada publicada (`Prose`, `Repetitive prose`, `Code creation`,
  `Repetitive code creation`, `Code edit`, `Repetitive code edit`), com o texto exato de cada pedido;
- escrever o relatório em Markdown a partir do JSON medido (`results_ryzen_ai_max_395_85w.json`).

@package napkin.benchmarks
@llmdoc Roda só em CPU, no Windows e no Linux; não abre o motor. Textos para a pessoa, opções de CLI, cargas de
        benchmark e relatórios gerados em inglês; identificadores internos e `@llmdoc` em português.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

CAMINHO_JSON = Path(__file__).resolve().parent / "results_ryzen_ai_max_395_85w.json"
"""JSON medido da rodada publicada."""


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

    @param dados Estrutura do JSON medido (`metadata`, `memory_by_mode_and_batch`, `results`).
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
            "2. **After-Inference-Start Timing:** The GPU weight resident and the batch session (`POST /api/engine/start`) are already open before timing begins (`preparo_ms = 0`). Prefill timing starts when the request enters the engine (`start`) and ends when the first output token is ready (`phase = generating`); decode timing spans from the first token to completion.",
            "3. **Cold vs. Warm `Radix` Prefix Regimes (`--cache-modes cold,warm`):** In `cold` mode (default), every request prepends a unique deterministic session header at the opening of the user message (well within the first `2,048`-token Radix block) and selects a distinct passage offset so the first block hash never collides (`reused_tokens == 0` asserted fail-loud on actual `end` reuse). In `warm` mode (`--warm-radix`, contexts `>= 2,560`), an untimed priming pass per `(mode, temperature, batch, context, workload)` cell populates the `2,048`-token Radix blocks of the shared prefix and every measured slot asserts effective `reused_tokens >= 2,048`.",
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
            "| **Multi-Slot HIP Graph Serving (`B=1..4`)** | **Pre-captured Native `HIP Graphs`** (`J1`, `J2`, `J3`, `J4` sub-batching) + **1-Bit and 2-Bit `lm_head` Triage with Exact Refinement (`cabeca_triagem_m16.h`)** + **16 KiB Sliced-LDS `qsa_selecionar` (`Occ=14`)** | Eliminates host kernel-launch overhead across ~716 compiled `gfx1151` kernels (**`0 B/lane` spill**), computing exact logits only for the vocabulary rows that survive a statistical triage (greedy, or sampling without `top_p` and `top_k`) and amortizing MoE expert reads across concurrent slots. |",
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
            f"## {prox_sec}. Rendering This Report",
            "",
            "```powershell",
            "# Render the core 144-cell report (Sections 1-12.2) on CPU from the recorded JSON without overwriting BENCHMARKS.md:",
            "python benchmarks\\run_benchmarks.py --output-markdown benchmarks\\BENCHMARKS_144.md",
            "```",
            "",
        ]
    )
    return "\n".join(linhas)


def main() -> int:
    """Escreve o relatório em Markdown a partir do JSON medido.

    @return int Código de saída (`0` em sucesso).
    @throws FileNotFoundError JSON ausente.
    @llmdoc `--output-markdown` é obrigatório para nunca sobrescrever `BENCHMARKS.md` por omissão.
    """
    parser = argparse.ArgumentParser(
        description="Render the official NAPKIN 144-cell benchmark report from the recorded JSON (CPU only)."
    )
    parser.add_argument("--input-json", type=Path, default=CAMINHO_JSON,
                        help="recorded benchmark results (default: %(default)s)")
    parser.add_argument("--output-markdown", type=Path, required=True, help="Markdown file to write")
    parser.add_argument("--no-qwen4-reference", action="store_true",
                        help="omit the static Qwen4-35B-A3B reference section")
    args = parser.parse_args()
    dados = json.loads(args.input_json.read_text(encoding="utf-8"))
    relatorio = gerar_relatorio_markdown(dados, incluir_referencia_qwen4=not args.no_qwen4_reference)
    args.output_markdown.write_text(relatorio, encoding="utf-8", newline="\n")
    print(f"[BENCH] Markdown report rendered from {args.input_json} -> {args.output_markdown}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
