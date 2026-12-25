"""Gera `assets/charts/00_tok_s.png`, o gráfico do README: os três modelos em tokens por segundo na versão atual.

Responsabilidades:
- Ler as medições de `benchmarks/results_v2.8.0_93w.json`, o mesmo teste nos três modelos;
- Desenhar três painéis: prefill por tamanho de prompt, decode por tipo de texto e quatro pedidos juntos;
- Com `--tabela`, imprimir os mesmos números em Markdown, para o README e o BENCHMARKS.

@package benchmarks
@llmdoc Executa apenas em CPU com `matplotlib`, no mesmo tema escuro de `gerar_graficos.py`. Rótulos do gráfico em inglês. O nome do
        arquivo não leva a versão: cada release troca o JSON e regrava a mesma imagem.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from gerar_graficos import COR_SUBTEXTO, COR_TEXTO, PASTA_GRAFICOS, configurar_estilo_base, estilizar_eixo, plt

CAMINHO_MEDICOES = Path(__file__).resolve().parent / "results_v2.8.0_93w.json"
CORES = {"Qwen3.8-Flash-Next": "#38bdf8", "Qwen4-35B-A3B": "#f59e0b", "Mistral 5 Nano": "#a78bfa"}
"""Modelos na ordem do README e a cor de cada um."""
TEXTOS = (("json", "JSON"), ("code", "Code"), ("math", "Math"), ("prose", "Prose"))
"""Chave e rótulo de cada prompt curto."""


def resumir(modelo: dict) -> dict:
    """Mediana de cada métrica de um modelo.

    @param modelo Item de `models` do JSON.
    @return dict Prefill e decode por contexto, decode por tipo de texto e total dos quatro pedidos, em tok/s.
    @throws KeyError Se faltar uma medição.
    """
    contextos = sorted({m["context"] for m in modelo["contexts"]})
    por_contexto = {campo: {c: statistics.median(m[campo] for m in modelo["contexts"] if m["context"] == c) for c in contextos}
                    for campo in ("prefill_tok_s", "decode_tok_s")}
    return {"prefill": por_contexto["prefill_tok_s"], "decode_contexto": por_contexto["decode_tok_s"],
            "decode": {t: statistics.median(m["decode_tok_s"] for m in modelo["short_prompts"][t]) for t, _ in TEXTOS},
            "quatro": statistics.median(g["total_tok_s"] for g in modelo["four_requests"])}


def rotulo_contexto(tokens: int) -> str:
    """Tamanho do prompt em milhares.

    @param tokens Tamanho nominal do prompt.
    @return str Por exemplo, `4k`; o maior ponto, 261.600, sai como `256k`.
    """
    return f"{round(tokens / 1024)}k" if tokens < 200000 else "256k"


def imprimir_tabela(resumos: dict[str, dict]) -> None:
    """Imprime a tabela em Markdown, uma linha por métrica e uma coluna por modelo.

    @param resumos Resultado de `resumir` por modelo.
    @return None.
    """
    primeiro = next(iter(resumos.values()))
    linhas = [(f"Prefill, {rotulo_contexto(c)} prompt", [f"{r['prefill'][c]:,.0f}" for r in resumos.values()]) for c in primeiro["prefill"]]
    linhas += [(f"Decode, {nome}", [f"{r['decode'][t]:.1f}" for r in resumos.values()]) for t, nome in TEXTOS]
    linhas += [(f"Decode, after {'an' if c == 8192 else 'a'} {rotulo_contexto(c)} prompt",[f"{r['decode_contexto'][c]:.1f}" for r in resumos.values()])
               for c in primeiro["decode_contexto"]]
    linhas.append(("Four requests together, total", [f"{r['quatro']:.1f}" for r in resumos.values()]))
    print("| | " + " | ".join(resumos) + " |")
    print("| :--- |" + " ---: |" * len(resumos))
    for nome, valores in linhas:
        print(f"| {nome} | " + " | ".join(valores) + " |")


def desenhar(versao: str, resumos: dict[str, dict]) -> Path:
    """Grava a imagem dos três painéis.

    @param versao Versão medida, para o título.
    @param resumos Resultado de `resumir` por modelo.
    @return Path Caminho da imagem.
    """
    configurar_estilo_base()
    figura, (leitura, escrita, juntos) = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160, width_ratios=(1.15, 1.35, 0.7))
    figura.subplots_adjust(top=0.78, bottom=0.14, left=0.055, right=0.99, wspace=0.17)
    largura = 0.27
    for i, (nome, resumo) in enumerate(resumos.items()):
        contextos = list(resumo["prefill"])
        valores = list(resumo["prefill"].values())
        leitura.plot(range(len(contextos)), valores, color=CORES[nome], marker="o", linewidth=2.4, markersize=6, label=nome, zorder=3)
        for x, v in enumerate(valores):
            leitura.annotate(f"{v:,.0f}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9.5, color=COR_TEXTO)
        barras = escrita.bar([x + (i - 1) * (largura + 0.02) for x in range(len(TEXTOS))], list(resumo["decode"].values()), width=largura,
                             color=CORES[nome], zorder=3)
        escrita.bar_label(barras, fmt="{:.0f}", padding=3, fontsize=10, fontweight="bold", color=COR_TEXTO)
        barra = juntos.bar(i, resumo["quatro"], width=0.62, color=CORES[nome], zorder=3)
        juntos.bar_label(barra, fmt="{:.0f}", padding=3, fontsize=11, fontweight="bold", color=COR_TEXTO)
    leitura.set_xticks(range(len(contextos)), [rotulo_contexto(c) for c in contextos])
    leitura.set_ylim(0, max(max(r["prefill"].values()) for r in resumos.values()) * 1.14)
    escrita.set_xticks(range(len(TEXTOS)), [r for _, r in TEXTOS], fontsize=11, color=COR_TEXTO)
    juntos.set_xticks([])
    for eixo, titulo in ((leitura, "Prefill, by prompt size"), (escrita, "Decode, one request"), (juntos, "Four requests, total")):
        estilizar_eixo(eixo)
        eixo.set_title(titulo, fontsize=12.5, fontweight="bold", pad=10)
        eixo.tick_params(axis="x", length=0)
    escrita.margins(y=0.12)
    juntos.margins(y=0.12)
    leitura.set_ylabel("tokens per second", fontsize=11)
    figura.suptitle(f"NAPKIN {versao}", fontsize=15, fontweight="bold", x=0.055, y=0.965, ha="left")
    figura.legend(*leitura.get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=11.5, bbox_to_anchor=(0.99, 0.985))
    figura.text(0.5, 0.025, "AMD Ryzen AI Max+ 395, 93 W, Windows 11 · GPU only · --fast · temperature 0 · measured through the HTTP server",
                ha="center", fontsize=10, color=COR_SUBTEXTO)
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_GRAFICOS / "00_tok_s.png"
    figura.savefig(destino)
    plt.close(figura)
    return destino


def principal() -> None:
    """Desenha o gráfico ou, com `--tabela`, imprime a tabela.

    @return None.
    """
    dados = json.loads(CAMINHO_MEDICOES.read_text(encoding="utf-8"))
    resumos = {nome: resumir(dados["models"][nome]) for nome in CORES}
    if "--tabela" in sys.argv[1:]:
        imprimir_tabela(resumos)
    else:
        print(desenhar(dados["version"], resumos))


if __name__ == "__main__":
    principal()
