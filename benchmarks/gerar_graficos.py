"""Gera os 4 gráficos oficiais de performance do NAPKIN em `assets/charts/` a partir do JSON medido.

Responsabilidades:
- Ler diretamente os dados brutos medidos em `benchmarks/results_ryzen_ai_max_395_85w.json` (sem valores inventados);
- Produzir 4 visualizações de alta resolução em tema escuro GitHub (`#0d1117`) para `README.md` e `BENCHMARKS.md`:
  1. `01_decode_scaling_b1_to_b4.png`: escalabilidade de decode (`B=1, 2, 4`) `avg` + picos `max tok/s` (`--fast` vs Normal);
  2. `02_context_scaling_0_to_32k.png`: estabilidade de decode de `0` até `32,768` tokens de contexto (`B=1` e `B=4`);
  3. `03_cold_prefill_85w.png`: cold prefill `100%` frio (`cached_tokens = 0`) a 85 W (`Qwen3.8-Flash-Next` + `Qwen4-35B-A3B`);
  4. `04_unified_memory_and_kernels.png`: uso real de memória unificada (`DXCore`) nos 128 GB + atestação de `0 B/lane` nos kernels `gfx1151`.

@package benchmarks
@llmdoc Executa apenas em CPU com `matplotlib` e `numpy` (`Agg`), sem tocar GPU ou rede. Identificadores internos e
        docblocks em pt-BR; títulos, legendas e rótulos dos gráficos em inglês conforme a superfície pública do NAPKIN.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

RAIZ_REPO = Path(__file__).resolve().parent.parent
CAMINHO_JSON = RAIZ_REPO / "benchmarks" / "results_ryzen_ai_max_395_85w.json"
PASTA_GRAFICOS = RAIZ_REPO / "assets" / "charts"

COR_FUNDO = "#0d1117"
COR_PAINEL = "#131924"
COR_GRADE = "#243044"
COR_BORDA = "#2c3a52"
COR_TEXTO = "#e6edf3"
COR_SUBTEXTO = "#9aa7b8"

PALETA_CARGAS = {
    "prose": "#38bdf8",
    "repetitive_prose": "#2dd4bf",
    "code_creation": "#f59e0b",
    "repetitive_code_creation": "#ef4444",
    "code_edit": "#a855f7",
    "repetitive_code_edit": "#22c55e",
}

ROTULOS_CARGAS = {
    "prose": "Prose",
    "repetitive_prose": "Rep. Prose",
    "code_creation": "Code Creation",
    "repetitive_code_creation": "Rep. Code",
    "code_edit": "Code Edit",
    "repetitive_code_edit": "Rep. Edit",
}

ORDEM_CARGAS = (
    "prose",
    "code_creation",
    "code_edit",
    "repetitive_prose",
    "repetitive_code_creation",
    "repetitive_code_edit",
)


def configurar_estilo_base() -> None:
    """Configura o tema escuro global do Matplotlib no padrão visual do GitHub/REDLINE.

    @return None.
    @llmdoc Mantém contraste alto para leitura em fundo escuro e claro do GitHub e Reddit.
    """
    plt.rcParams.update(
        {
            "figure.facecolor": COR_FUNDO,
            "axes.facecolor": COR_PAINEL,
            "axes.edgecolor": COR_BORDA,
            "axes.labelcolor": COR_TEXTO,
            "text.color": COR_TEXTO,
            "xtick.color": COR_SUBTEXTO,
            "ytick.color": COR_SUBTEXTO,
            "grid.color": COR_GRADE,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "savefig.facecolor": COR_FUNDO,
            "savefig.edgecolor": COR_FUNDO,
        }
    )


def estilizar_eixo(ax: plt.Axes, *, grade_x: bool = False, grade_y: bool = True) -> None:
    """Aplica estilo consistente de bordas e grade ao eixo informado.

    @param ax Eixo do Matplotlib.
    @param grade_x Habilita grade vertical quando verdadeiro.
    @param grade_y Habilita grade horizontal quando verdadeiro.
    @return None.
    @llmdoc Remove spines superior e direita para reduzir ruído visual.
    """
    ax.set_facecolor(COR_PAINEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COR_BORDA)
    ax.spines["bottom"].set_color(COR_BORDA)
    ax.set_axisbelow(True)
    if grade_y:
        ax.yaxis.grid(True, alpha=0.65)
    if grade_x:
        ax.xaxis.grid(True, alpha=0.45)


def carregar_dados() -> dict:
    """Lê o arquivo JSON oficial de resultados medidos em 85 W.

    @return dict Estrutura completa do JSON de benchmark.
    @throws FileNotFoundError Se o JSON oficial não existir.
    @llmdoc Falha alto se o JSON não estiver presente.
    """
    if not CAMINHO_JSON.is_file():
        raise FileNotFoundError(f"JSON oficial não encontrado: {CAMINHO_JSON}")
    return json.loads(CAMINHO_JSON.read_text(encoding="utf-8"))


def indexar_celulas(dados: dict) -> dict[tuple[str, int, int, str], dict]:
    """Indexa as células `cold` por `(modo, batch_size, target_context, workload_key)`.

    @param dados Estrutura JSON carregada.
    @return dict Índice direto para consulta nas funções de gráfico.
    @llmdoc Considera apenas células `cache_mode == 'cold'`.
    """
    indice: dict[tuple[str, int, int, str], dict] = {}
    for c in dados["results"]:
        if c.get("cache_mode", "cold") != "cold":
            continue
        chave = (str(c["mode"]), int(c["batch_size"]), int(c["target_context"]), str(c["workload_key"]))
        indice[chave] = c
    return indice


def gerar_grafico_01_decode_scaling(dados: dict, indice: dict) -> Path:
    """Gera `01_decode_scaling_b1_to_b4.png` com decode médio (`avg`) e picos (`max tok/s`) em `B=1, 2, 4`.

    @param dados Estrutura JSON oficial.
    @param indice Índice de células `cold`.
    @return Path Caminho do PNG gravado.
    @llmdoc Compara lado a lado `--fast` (`MK395_GDN_MXFP4=6`) e `Normal` (`INT8`), destacando picos de `140.6` e `235.6 tok/s`.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=180, sharey=True)
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.06, right=0.985, wspace=0.06)

    cargas_exibidas = (
        ("prose", "Dense Prose", "#38bdf8"),
        ("code_creation", "Code Creation", "#f59e0b"),
        ("code_edit", "Code Edit", "#a855f7"),
        ("repetitive_code_creation", "Rep. Code", "#ef4444"),
    )
    lotes = (1, 2, 4)
    rotulos_x = ["B=1\n(1×262k · DFlash2 T=8)", "B=2\n(2×131k · MTP k=3)", "B=4\n(4×65k · MTP k=3)"]
    x = np.arange(len(lotes))
    largura = 0.19

    paineis = [
        (
            "fast",
            "Opt-In --fast Mode (MK395_GDN_MXFP4=6 · Vision Active)\n"
            "76.18–76.99 GiB Total DXCore · Zero MoE Experts Altered",
        ),
        (
            "normal",
            "Normal Mode (Default INT8 Dense · Token-Exact δ = 0)\n"
            "77.69–78.78 GiB Total DXCore · 100% Reference Precision",
        ),
    ]

    for ax, (modo, titulo_painel) in zip(axes, paineis):
        estilizar_eixo(ax)
        ax.set_title(titulo_painel, fontsize=11.5, fontweight="bold", pad=12, color=COR_TEXTO)

        for idx_c, (chave_c, rotulo_c, cor) in enumerate(cargas_exibidas):
            medias = []
            picos = []
            for b in lotes:
                cel = indice[(modo, b, 0, chave_c)]
                medias.append(float(cel["decode_tok_s"]["avg"]))
                picos.append(float(cel["decode_tok_s"]["max"]))
            pos = x + (idx_c - 1.5) * largura
            barras = ax.bar(pos, medias, width=largura * 0.90, color=cor, alpha=0.92, label=rotulo_c, zorder=3)
            for bx, m_val in zip(barras, medias):
                ax.text(
                    bx.get_x() + bx.get_width() / 2,
                    m_val + 2.8,
                    f"{m_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color=COR_TEXTO,
                )

        # Anota o maior pico real medido em cada tamanho de lote (sobre todas as 6 cargas)
        for idx_b, b in enumerate(lotes):
            pico_b = max(
                float(indice[(modo, b, ctx, ck)]["decode_tok_s"]["max"])
                for ctx in (0, 4096, 8192, 32768)
                for ck in ORDEM_CARGAS
            )
            ax.scatter([x[idx_b]], [pico_b], color="#facc15", edgecolor="#0d1117", s=72, zorder=6, marker="D")
            ax.annotate(
                f"Peak: {pico_b:.1f} tok/s",
                xy=(x[idx_b], pico_b),
                xytext=(x[idx_b], pico_b + 9.5),
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#fde047",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#1c2433", "edgecolor": "#eab308", "linewidth": 0.9},
            )

        ax.set_xticks(x)
        ax.set_xticklabels(rotulos_x, fontsize=9.8, color=COR_TEXTO)
        ax.set_ylim(0, 268)

    axes[0].set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=11.5, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#facc15", markeredgecolor="#0d1117", markersize=8)
    )
    labels.append("Measured Peak Burst (max tok/s across 6 workloads)")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        frameon=True,
        facecolor="#161e2b",
        edgecolor=COR_BORDA,
        fontsize=9.4,
    )

    fig.suptitle(
        "NAPKIN on AMD Ryzen AI Max+ 395 (Windows 11 · Verified 85 W) — Qwen3.8-Flash-Next Decode Scaling",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
        color=COR_TEXTO,
    )
    fig.text(
        0.5,
        0.025,
        "Measured live on ASUS ROG Flow Z13 (gfx1151 40 CUs + XDNA 2 NPU, 128 GB LPDDR5X-8000) · Greedy T=0.0 · Non-thinking · Bars = short-context avg, Diamonds = peak max tok/s",
        ha="center",
        fontsize=8.8,
        color=COR_SUBTEXTO,
    )

    destino = PASTA_GRAFICOS / "01_decode_scaling_b1_to_b4.png"
    fig.savefig(destino)
    plt.close(fig)
    return destino


def _distribuir_posicoes_y(valores: list[float], passo_minimo: float) -> list[float]:
    """Separa posições verticais de rótulos mantendo a ordem e garantindo espaçamento mínimo sem sobreposição.

    @param valores Valores originais em `y`.
    @param passo_minimo Distância mínima em unidades do eixo `y` entre dois rótulos adjacentes.
    @return list[float] Posições ajustadas na mesma ordem de entrada.
    @llmdoc Ordena os índices pelo valor, empurra para cima quando a diferença for menor que `passo_minimo` e
            recentraliza levemente o grupo para manter cada rótulo próximo à sua curva.
    """
    ordem = sorted(range(len(valores)), key=lambda i: valores[i])
    ajustados = [valores[i] for i in ordem]
    for k in range(1, len(ajustados)):
        if ajustados[k] - ajustados[k - 1] < passo_minimo:
            ajustados[k] = ajustados[k - 1] + passo_minimo
    # Recentraliza para não subir demais acima do bloco superior
    desloc = float(np.mean([valores[i] for i in ordem]) - np.mean(ajustados))
    ajustados = [v + desloc for v in ajustados]
    resultado = [0.0] * len(valores)
    for pos_ord, idx_orig in enumerate(ordem):
        resultado[idx_orig] = ajustados[pos_ord]
    return resultado


def gerar_grafico_02_context_scaling(dados: dict, indice: dict) -> Path:
    """Gera `02_context_scaling_0_to_32k.png` mostrando estabilidade de decode de `0` até `32k` tokens.

    @param dados Estrutura JSON oficial.
    @param indice Índice de células `cold`.
    @return Path Caminho do PNG gravado.
    @llmdoc Usa o corpus real de Domínio Público (`cached_tokens = 0`) em `B=1` e `B=4` no modo `--fast`.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), dpi=180)
    fig.subplots_adjust(top=0.78, bottom=0.17, left=0.06, right=0.985, wspace=0.13)

    contextos = (0, 4096, 8192, 32768)
    rotulos_ctx = ["0\n(short)", "4,096\n(4k)", "8,192\n(8k)", "32,768\n(32k)"]
    x = np.arange(len(contextos))

    series = (
        ("repetitive_code_creation", "Repetitive Code Creation", "#ef4444", "o"),
        ("repetitive_prose", "Repetitive Prose", "#2dd4bf", "s"),
        ("code_edit", "Code Edit", "#a855f7", "^"),
        ("code_creation", "Code Creation", "#f59e0b", "D"),
        ("prose", "Dense Prose", "#38bdf8", "v"),
    )

    configs = [
        (1, "Single-Stream B=1 (1×262k · DFlash2 T=8 + Lookup + MTP k=3)", 132, 7.5),
        (4, "4-Way Concurrent B=4 (4×65k · Aggregate Across 4 Simultaneous Users)", 218, 12.0),
    ]

    for ax, (b, titulo, y_max, passo_y) in zip(axes, configs):
        estilizar_eixo(ax)
        ax.set_title(titulo, fontsize=11.3, fontweight="bold", pad=12, color=COR_TEXTO)

        curvas = []
        for chave_c, rotulo, cor, marcador in series:
            vals = [float(indice[("fast", b, ctx, chave_c)]["decode_tok_s"]["avg"]) for ctx in contextos]
            ax.plot(
                x,
                vals,
                color=cor,
                marker=marcador,
                linewidth=2.4,
                markersize=7.5,
                label=rotulo,
                zorder=4,
            )
            curvas.append((vals, cor))

        ys_ini = _distribuir_posicoes_y([c[0][0] for c in curvas], passo_y)
        ys_fim = _distribuir_posicoes_y([c[0][-1] for c in curvas], passo_y)
        for (vals, cor), yi, yf in zip(curvas, ys_ini, ys_fim):
            ax.text(x[0] - 0.08, yi, f"{vals[0]:.1f}", ha="right", va="center", fontsize=8.6, fontweight="bold", color=cor)
            ax.text(x[-1] + 0.08, yf, f"{vals[-1]:.1f}", ha="left", va="center", fontsize=8.6, fontweight="bold", color=cor)

        ax.set_xticks(x)
        ax.set_xticklabels(rotulos_ctx, fontsize=9.8, color=COR_TEXTO)
        ax.set_xlim(-0.42, 3.42)
        ax.set_xlabel("Input Context Length per Slot (Authentic Public-Domain Corpus · 0% Cache Reuse)", fontsize=9.4, labelpad=8)
        ax.set_ylim(0, y_max)

    axes[0].set_ylabel("Average Decode Throughput (tok/s)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Aggregate B=4 Decode Throughput (tok/s)", fontsize=11.5, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        frameon=True,
        facecolor="#161e2b",
        edgecolor=COR_BORDA,
        fontsize=9.3,
    )

    fig.suptitle(
        "NAPKIN Long-Context Decode Stability — Qwen3.8-Flash-Next (--fast, 0 to 32,768 Tokens @ 85 W)",
        fontsize=14.3,
        fontweight="bold",
        y=0.975,
        color=COR_TEXTO,
    )
    fig.text(
        0.5,
        0.025,
        "Linear GDN recurrence + sparse QSA Top-K selection preserve flat throughput out to 32k context on Windows 11 (greedy T=0.0, Non-thinking)",
        ha="center",
        fontsize=8.8,
        color=COR_SUBTEXTO,
    )

    destino = PASTA_GRAFICOS / "02_context_scaling_0_to_32k.png"
    fig.savefig(destino)
    plt.close(fig)
    return destino


def gerar_grafico_03_cold_prefill(dados: dict, indice: dict) -> Path:
    """Gera `03_cold_prefill_85w.png` com cold prefill `100%` frio (`cached_tokens = 0`) a 85 W.

    @param dados Estrutura JSON oficial.
    @param indice Índice de células `cold`.
    @return Path Caminho do PNG gravado.
    @llmdoc Painel esquerdo: Qwen3.8-Flash-Next (`4k, 8k, 32k`, `--fast` vs Normal, avg e max); painel direito:
            comparação com `Qwen4-35B-A3B` (`3,009 tok/s` @ `4k`, `2,731 tok/s` @ `8k`).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.985, wspace=0.15)

    # Painel esquerdo: Qwen3.8-Flash-Next B=1 cold prefill (4k, 8k, 32k)
    ax0 = axes[0]
    estilizar_eixo(ax0)
    ax0.set_title(
        "Qwen3.8-Flash-Next — 100% Cold Prefill (B=1, XDNA 2 NPU Active)\nAverage Across 6 Workloads & Measured Peak Burst",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )

    ctxs = (4096, 8192, 32768)
    x0 = np.arange(len(ctxs))
    w0 = 0.28

    fast_avg = [float(np.mean([indice[("fast", 1, c, k)]["prefill_tok_s"]["avg"] for k in ORDEM_CARGAS])) for c in ctxs]
    fast_max = [max(float(indice[("fast", 1, c, k)]["prefill_tok_s"]["max"]) for k in ORDEM_CARGAS) for c in ctxs]
    norm_avg = [float(np.mean([indice[("normal", 1, c, k)]["prefill_tok_s"]["avg"] for k in ORDEM_CARGAS])) for c in ctxs]
    norm_max = [max(float(indice[("normal", 1, c, k)]["prefill_tok_s"]["max"]) for k in ORDEM_CARGAS) for c in ctxs]

    b_fast = ax0.bar(x0 - w0 / 2 - 0.02, fast_avg, width=w0, color="#ef4444", alpha=0.92, label="--fast (MXFP4 dense) avg", zorder=3)
    b_norm = ax0.bar(x0 + w0 / 2 + 0.02, norm_avg, width=w0, color="#06b6d4", alpha=0.92, label="Normal (INT8 dense) avg", zorder=3)

    for bar, avg_v, max_v in zip(b_fast, fast_avg, fast_max):
        cx = bar.get_x() + bar.get_width() / 2
        ax0.text(cx, avg_v + 24, f"{avg_v:,.0f}\n(max {max_v:,.0f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#fca5a5")
    for bar, avg_v, max_v in zip(b_norm, norm_avg, norm_max):
        cx = bar.get_x() + bar.get_width() / 2
        ax0.text(cx, avg_v + 24, f"{avg_v:,.0f}\n(max {max_v:,.0f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#67e8f9")

    ax0.set_xticks(x0)
    ax0.set_xticklabels(["4,096 Tokens\n(4k Cold)", "8,192 Tokens\n(8k Cold)", "32,768 Tokens\n(32k Cold)"], fontsize=9.8, color=COR_TEXTO)
    ax0.set_ylabel("Cold Prefill Throughput (tok/s)", fontsize=11.5, fontweight="bold")
    ax0.set_ylim(0, 1920)
    ax0.legend(loc="upper center", ncol=2, frameon=True, facecolor="#161e2b", edgecolor=COR_BORDA, fontsize=9.0)

    # Painel direito: ambos os modelos do catálogo em 85 W (Qwen3.8-Flash-Next vs Qwen4-35B-A3B)
    ax1 = axes[1]
    estilizar_eixo(ax1)
    ax1.set_title(
        "Dual-Model Cold Prefill at 85 W (Windows 11)\nQwen3.8-Flash-Next (~63 GiB) vs Qwen4-35B-A3B (~19.7 GiB)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )

    cats = ["4k Cold\n(Peak / Measured)", "8k Cold\n(Code / Peak)", "8k Cold\n(Prose)"]
    x1 = np.arange(len(cats))
    w1 = 0.32
    fn_vals = [
        max(float(indice[("normal", 1, 4096, k)]["prefill_tok_s"]["max"]) for k in ORDEM_CARGAS),
        max(float(indice[("normal", 1, 8192, k)]["prefill_tok_s"]["max"]) for k in ORDEM_CARGAS),
        float(indice[("normal", 1, 8192, "prose")]["prefill_tok_s"]["avg"]),
    ]
    # Valores exatos da validação A-B-B-A 85 W na Seção 12 de BENCHMARKS.md
    q4_vals = [3009.0, 2731.0, 2551.0]

    bars_fn = ax1.bar(x1 - w1 / 2 - 0.02, fn_vals, width=w1, color="#ef4444", alpha=0.92, label="Qwen3.8-Flash-Next (48L · 512E)", zorder=3)
    bars_q4 = ax1.bar(x1 + w1 / 2 + 0.02, q4_vals, width=w1, color="#22c55e", alpha=0.92, label="Qwen4-35B-A3B (40L · 256E)", zorder=3)

    for bar, val in zip(bars_fn, fn_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 45, f"{val:,.0f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=COR_TEXTO)
    for bar, val in zip(bars_q4, q4_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 45, f"{val:,.0f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#86efac")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=9.6, color=COR_TEXTO)
    ax1.set_ylim(0, 3450)
    ax1.legend(loc="upper right", frameon=True, facecolor="#161e2b", edgecolor=COR_BORDA, fontsize=9.0)

    fig.suptitle(
        "NAPKIN — 100% Cold Prefill Throughput on Windows 11 (Zero Linux / Zero amd_iommu=off · Verified 85 W)",
        fontsize=14.0,
        fontweight="bold",
        y=0.965,
        color=COR_TEXTO,
    )
    fig.text(
        0.5,
        0.025,
        "100% cold prefill (cached_tokens = 0 enforced) · Chunked M8B 2,048-token GPU tiles overlapped with XDNA 2 NPU Layer-0 dense prefill & async CPU Engram gather",
        ha="center",
        fontsize=8.8,
        color=COR_SUBTEXTO,
    )

    destino = PASTA_GRAFICOS / "03_cold_prefill_85w.png"
    fig.savefig(destino)
    plt.close(fig)
    return destino


def gerar_grafico_04_memoria_e_kernels(dados: dict) -> Path:
    """Gera `04_unified_memory_and_kernels.png` com memória `DXCore` nos 128 GB e atestação de `0 B/lane` spill.

    @param dados Estrutura JSON oficial.
    @return Path Caminho do PNG gravado.
    @llmdoc Destaca os ~50 GiB livres para Windows 11 + navegador + Claude Code e os 716/712 kernels nativos com 0 spill.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=180, gridspec_kw={"width_ratios": [1.22, 1.05]})
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.11, right=0.985, wspace=0.28)

    # Painel esquerdo: Memória unificada DXCore vs 128 GB totais
    ax0 = axes[0]
    estilizar_eixo(ax0, grade_x=True, grade_y=False)
    ax0.set_title(
        "Live Unified Memory Footprint (Windows 11 DXCore · 128 GiB System)\nQwen3.8-Flash-Next Leaves ~50 GiB Free for OS, Browser & Claude Code",
        fontsize=10.8,
        fontweight="bold",
        pad=12,
    )

    mem = dados["memory_by_mode_and_batch"]
    linhas_mem = [
        ("--fast B=1\n(1×262k)", mem["fast"]["1"]),
        ("--fast B=2\n(2×131k)", mem["fast"]["2"]),
        ("--fast B=4\n(4×65k + Vision)", mem["fast"]["4"]),
        ("Normal B=1\n(1×262k)", mem["normal"]["1"]),
        ("Normal B=2\n(2×131k)", mem["normal"]["2"]),
        ("Normal B=4\n(4×65k + Vision)", mem["normal"]["4"]),
    ]
    y = np.arange(len(linhas_mem))[::-1]
    h = 0.56

    pesos = [float(item[1]["resident_weights_gib"]) for item in linhas_mem]
    sessao = [float(item[1]["total_kernel_gpu_memory_gib"]) - float(item[1]["resident_weights_gib"]) for item in linhas_mem]
    totais = [float(item[1]["total_kernel_gpu_memory_gib"]) for item in linhas_mem]
    livres = [128.0 - t for t in totais]

    ax0.barh(y, pesos, height=h, color="#3b82f6", alpha=0.92, label="Resident Weights (Delta-E8M0 lossless)", zorder=3)
    ax0.barh(y, sessao, left=pesos, height=h, color="#f59e0b", alpha=0.92, label="KV Cache + Arenas + Engram + Radix + Vision", zorder=3)
    ax0.barh(y, livres, left=totais, height=h, color="#166534", alpha=0.42, edgecolor="#22c55e", linewidth=0.9, label="Free RAM for Windows 11 + Apps + Claude Code", zorder=2)

    for yi, p_v, t_v, l_v in zip(y, pesos, totais, livres):
        ax0.text(p_v / 2, yi, f"{p_v:.2f} GiB", ha="center", va="center", fontsize=8.4, fontweight="bold", color=COR_TEXTO)
        ax0.text(t_v + 1.4, yi, f"Total: {t_v:.2f} GiB  |  ~{l_v:.1f} GiB free", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#86efac")

    ax0.axvline(128.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax0.set_yticks(y)
    ax0.set_yticklabels([item[0] for item in linhas_mem], fontsize=9.0, color=COR_TEXTO)
    ax0.set_xlim(0, 134)
    ax0.set_xlabel("Unified System Memory (GiB)", fontsize=10.5, fontweight="bold")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=True, facecolor="#161e2b", edgecolor=COR_BORDA, fontsize=8.4)

    # Painel direito: Atestação de kernels nativos & otimizações lossless
    ax1 = axes[1]
    estilizar_eixo(ax1, grade_x=True, grade_y=False)
    ax1.set_title(
        "Native gfx1151 Kernel & Memory Engineering Attestation\nCompiled with ROCm 10.2 (-O3 -flto=full · 0 B/lane Spill)",
        fontsize=10.8,
        fontweight="bold",
        pad=12,
    )

    blocos = [
        ("Qwen3.8-Flash-Next\nEngine DLL", 716, "#ef4444", "716 kernels · 0 B/lane spill · Vision + DFlash2"),
        ("Qwen4-35B-A3B\nEngine DLL", 712, "#06b6d4", "712 kernels · 0 B/lane spill · 4×131k profile"),
        ("Weight Resident\n(Delta-E8M0)", 4, "#a855f7", "4 GPU compress/verify kernels · -2.88 GiB δ=0"),
    ]
    y1 = np.arange(len(blocos))[::-1] + 1.2
    for yi, (_, qtd, cor, desc) in zip(y1, blocos):
        ax1.barh([yi], [max(qtd, 28)], height=0.52, color=cor, alpha=0.92, zorder=3)
        ax1.text(max(qtd, 28) + 18, yi, desc, ha="left", va="center", fontsize=8.7, fontweight="bold", color=COR_TEXTO)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([b[0] for b in blocos], fontsize=9.2, color=COR_TEXTO)
    ax1.set_xlim(0, 1850)
    ax1.set_ylim(-0.35, 3.85)
    ax1.set_xlabel("Compiled Native HIP Kernels (gfx1151)", fontsize=10.5, fontweight="bold")

    caixa_txt = (
        "Verified Memory & ISA Savings (Zero Quality Loss):\n"
        "• Lossless Delta-E8M0 SMEM MoE scales: -2.88 GiB VRAM (δ = 0 bit-exact)\n"
        "• Inactive .mkg1 scratch recycling: -250 to -866 MiB across B=1..4\n"
        "• Register spill gate: 0 B/lane across all 1,432 compiled kernels\n"
        "• Zero PyTorch · Static HIP Graphs · XDNA 2 NPU E3 · 2,048-tok Radix"
    )
    ax1.text(
        30,
        0.22,
        caixa_txt,
        fontsize=8.3,
        color="#d1fae5",
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#0b2a22", "edgecolor": "#10b981", "linewidth": 1.1},
    )

    fig.suptitle(
        "NAPKIN — 128 GB Unified Memory Efficiency & Native gfx1151 Compiler Attestation",
        fontsize=14.3,
        fontweight="bold",
        y=0.965,
        color=COR_TEXTO,
    )

    destino = PASTA_GRAFICOS / "04_unified_memory_and_kernels.png"
    fig.savefig(destino)
    plt.close(fig)
    return destino


def principal() -> None:
    """Executa a geração de todos os 4 gráficos oficiais em `assets/charts/`.

    @return None.
    @llmdoc Cria `assets/charts/` se ausente e grava os 4 arquivos PNG em 180 DPI.
    """
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    configurar_estilo_base()
    dados = carregar_dados()
    indice = indexar_celulas(dados)
    saidas = [
        gerar_grafico_01_decode_scaling(dados, indice),
        gerar_grafico_02_context_scaling(dados, indice),
        gerar_grafico_03_cold_prefill(dados, indice),
        gerar_grafico_04_memoria_e_kernels(dados),
    ]
    for s in saidas:
        print(f"[CHART] {s} ({s.stat().st_size:,} bytes)")


if __name__ == "__main__":
    principal()
