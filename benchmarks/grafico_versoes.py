"""Gera `assets/charts/00_v2.6.0_tok_s.png`: os três modelos em tokens por segundo, v2.5.0 contra v2.6.0.

Responsabilidades:
- Ler as medições de `benchmarks/results_v2.6.0_vs_v2.5.0_85w.json` e usar só as gerações com `counted` verdadeiro;
- Desenhar, para cada modelo, a mediana de três métricas: leitura de um prompt novo, decode de uma conversa e quatro
  pedidos juntos.

@package benchmarks
@llmdoc Executa apenas em CPU com `matplotlib`, no mesmo tema escuro de `gerar_graficos.py`. Rótulos do gráfico em inglês.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from gerar_graficos import COR_FUNDO, COR_SUBTEXTO, COR_TEXTO, PASTA_GRAFICOS, configurar_estilo_base, estilizar_eixo, plt

CAMINHO_MEDICOES = Path(__file__).resolve().parent / "results_v2.6.0_vs_v2.5.0_85w.json"
MODELOS = ("Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "Mistral 5 Nano")
VERSOES = (("v2.5.0", "#475569"), ("v2.6.0", "#f59e0b"))
PAINEIS = (
    ("Prefill, new 32k prompt", "new_prompt_32k", "prefill_tok_s", "{:,.0f}"),
    ("Decode, one request, 35k conversation", "next_turn_1", "decode_tok_s", "{:.1f}"),
    ("Four requests together, total output", "four_requests", "group_tok_s", "{:.1f}"),
)
"""Título, caso, campo e formato do rótulo de cada painel."""


def mediana(medicoes: list[dict], modelo: str, caso: str, campo: str, versao: str) -> float:
    """Mediana de uma métrica nas gerações válidas.

    @param medicoes Lista `runs` do JSON.
    @param modelo Nome do modelo.
    @param caso Caso medido.
    @param campo Campo em tok/s.
    @param versao Versão do NAPKIN.
    @return float Mediana em tok/s.
    @throws statistics.StatisticsError Se não houver medição válida.
    """
    return statistics.median(m[campo] for m in medicoes
                             if m["counted"] and (m["model"], m["case"], m["version"]) == (modelo, caso, versao))


def principal() -> None:
    """Grava o gráfico e imprime o caminho dele.

    @return None.
    """
    medicoes = json.loads(CAMINHO_MEDICOES.read_text(encoding="utf-8"))["runs"]
    configurar_estilo_base()
    figura, eixos = plt.subplots(1, len(PAINEIS), figsize=(15, 5), dpi=160)
    figura.subplots_adjust(top=0.80, bottom=0.15, left=0.055, right=0.99, wspace=0.16)
    largura = 0.38
    for eixo, (titulo, caso, campo, formato) in zip(eixos, PAINEIS):
        estilizar_eixo(eixo)
        eixo.set_title(titulo, fontsize=12.5, fontweight="bold", pad=12)
        for lado, (versao, cor) in enumerate(VERSOES):
            valores = [mediana(medicoes, modelo, caso, campo, versao) for modelo in MODELOS]
            barras = eixo.bar([i + (lado - 0.5) * (largura + 0.03) for i in range(len(MODELOS))], valores, width=largura,
                              color=cor, label=f"NAPKIN {versao}", zorder=3)
            eixo.bar_label(barras, [formato.format(v) for v in valores], padding=4, fontsize=11, fontweight="bold",
                           color=COR_TEXTO if lado else COR_SUBTEXTO)
        eixo.set_xticks(range(len(MODELOS)), MODELOS, fontsize=10.5, color=COR_TEXTO)
        eixo.margins(y=0.14)
        eixo.tick_params(axis="x", length=0)
    eixos[0].set_ylabel("tokens per second", fontsize=11)
    legenda = figura.legend(*eixos[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=12,
                            bbox_to_anchor=(0.5, 0.99))
    legenda.get_frame().set_facecolor(COR_FUNDO)
    figura.text(0.5, 0.025, "AMD Ryzen AI Max+ 395, 85 W, Windows 11 · --fast, 4 slots, temperature 0.7 · median of the valid runs",
                ha="center", fontsize=10, color=COR_SUBTEXTO)
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_GRAFICOS / "00_v2.6.0_tok_s.png"
    figura.savefig(destino)
    plt.close(figura)
    print(destino)


if __name__ == "__main__":
    principal()
