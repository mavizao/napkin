"""Ponto de entrada do servidor HTTP do NAPKIN.

Responsabilidades:
- Ler as opções do motor e somar a elas as do servidor (`llm_http_server.app.adicionar_opcoes`).
- Montar o motor, a troca de modelo e os leitores de métricas numa `Composicao` e entregá-la ao `llm_http_server`, que
  abre a sessão do motor antes de atender e serve até Ctrl+C, SIGTERM ou uma troca de modelo.

Uso: `python -m napkin.server --engine-config <JSON>` ou `python -m napkin.server --simulated`.

@package napkin.server.__main__
@llmdoc O `napkin serve` executa este módulo como processo filho e lê o código de saída: CODIGO_SAIDA_TROCA pede a troca
        de modelo gravada no arquivo de estado.
"""

from __future__ import annotations

import argparse
import os
import sys

from llm_http_server.app import adicionar_opcoes, executar, opcoes_de
from llm_http_server.contract import Composicao, LeitorMetricas, Marca

from .catalogo_modelos import ControladorTrocaModelo
from .motor import VAGAS_START, criar_motor

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")
MARCA = Marca(nome="NAPKIN", letra="N", prefixo_armazenamento="mk395", chave_extensao="x_napkin",
              variaveis_token=("NAPKIN_API_TOKEN",))
"""O prefixo é o das conversas e do tema que os navegadores já guardam."""


def leitores_de_metricas() -> tuple[LeitorMetricas, ...]:
    """Leitores das métricas da máquina: typeperf e ADL no Windows, `/proc` e sysfs no Linux."""
    if sys.platform == "win32":
        from .metricas.sistema import LeitorWindows

        return (LeitorWindows(),)
    from llm_http_server.metrics.linux_readers import LeitorHostLinux, LeitorSysfsAmd

    return LeitorSysfsAmd(), LeitorHostLinux()


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo (`llm_http_server.app.executar`).
    @throws SystemExit Opção inválida.
    @llmdoc Sem `--slots`, o motor real usa a chave `vagas` da configuração (ausente, 1) e o simulado atende uma
            requisição por vez.
    """
    analisador = argparse.ArgumentParser(prog="python -m napkin.server", description="HTTP server of the NAPKIN engine.")
    motor = analisador.add_mutually_exclusive_group(required=True)
    motor.add_argument("--engine-config", metavar="FILE", help="engine configuration JSON: serve the real engine")
    motor.add_argument("--simulated", action="store_true", help="serve the simulated engine (no GPU)")
    analisador.add_argument("--slots", type=int, choices=VAGAS_START,
                            help="concurrent requests: with the real engine, overrides the configuration and picks its slot "
                                 "profile; with the simulated one, 2 or 4 starts the batched simulator")
    adicionar_opcoes(analisador, BANCO_PADRAO)
    opcoes = analisador.parse_args(argumentos)
    if opcoes.simulated:
        instancia = criar_motor("simulado", opcoes.slots)
    else:
        instancia = criar_motor("real", opcoes.slots, configuracao=opcoes.engine_config)
    return executar(Composicao(marca=MARCA, motor=instancia, troca=ControladorTrocaModelo(),
                               leitores=leitores_de_metricas()), opcoes_de(opcoes))


if __name__ == "__main__":
    sys.exit(principal())
