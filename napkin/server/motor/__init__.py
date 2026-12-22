"""Motores de inferência do NAPKIN para o servidor HTTP.

Responsabilidades:
- Oferecer `criar_motor`, a fábrica usada pelo `__main__` e pelos benchmarks: o motor real, ou o simulado com 1, 2 ou
  4 vagas.

@package napkin.server.motor
@llmdoc Todos cumprem `llm_http_server.contract.Engine`.
"""

from __future__ import annotations

from llm_http_server.contract import Capabilities, Engine

from .base import MODELO_PADRAO

VAGAS_START = (1, 2, 4)


def criar_motor(nome: str, vagas: int | None = None, **opcoes) -> Engine:
    """Cria o motor pedido na linha de comando.

    @param nome "simulado" ou "real" (MotorReal de motor/real.py).
    @param vagas número de vagas do start (1, 2 ou 4) ou None quando não foi dado; no real, quando dado, vai como
           `vagas` ao construtor e sobrepõe a chave `vagas` da configuração.
    @param opcoes argumentos nomeados repassados ao construtor da classe escolhida.
    @return Motor instância pronta para uso.
    @throws ValueError quando `nome` não é um motor conhecido ou `vagas` está fora de 1, 2 e 4.
    @llmdoc O simulado de uma vaga é o do `llm_http_server`; com 2 ou 4 vagas é o `MotorLoteSimulado`, que passa pelo
            condutor do lote do NAPKIN. O import é tardio para que o simulado rode sem as dependências do motor real.
    """
    if vagas is not None and (isinstance(vagas, bool) or vagas not in VAGAS_START):
        raise ValueError(f"slots accepts only 1, 2 or 4: {vagas!r}")
    if nome == "simulado":
        if vagas is not None and vagas > 1:
            from .lote_simulado import MotorLoteSimulado

            return MotorLoteSimulado(capacidade=vagas, **opcoes)
        from llm_http_server.mock import SimulatedEngine

        return SimulatedEngine(**{"capabilities": Capabilities(slots=1, max_context=131072), "model": MODELO_PADRAO,
                                  **opcoes})
    if nome == "real":
        from .real import MotorReal

        if vagas is not None:
            opcoes["vagas"] = vagas
        return MotorReal(**opcoes)
    raise ValueError(f"unknown engine: {nome!r} (use 'simulado' or 'real')")
