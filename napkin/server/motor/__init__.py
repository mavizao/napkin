"""Pacote dos motores de inferência do servidor HTTP do mk395.

Responsabilidades:
- Reexportar a interface `Motor` e as constantes do contrato.
- Oferecer `criar_motor`, a fábrica usada pelo `__main__` para a opção `--motor simulado|real` e o número de vagas
  (`--vagas 1|2|4`).

@package napkin.server.motor
@llmdoc Ponto de entrada do pacote motor: `Motor`, constantes do contrato e a fábrica `criar_motor`.
"""

from __future__ import annotations

from .base import (
    CHAVES_METRICAS,
    CONTEXTO_MAX_PADRAO,
    ESTADOS,
    FASES,
    MODELO_PADRAO,
    MOTIVOS_FIM,
    PAPEIS,
    TIPOS_EVENTO,
    Motor,
)

__all__ = [
    "CHAVES_METRICAS",
    "CONTEXTO_MAX_PADRAO",
    "ESTADOS",
    "FASES",
    "MODELO_PADRAO",
    "MOTIVOS_FIM",
    "PAPEIS",
    "TIPOS_EVENTO",
    "Motor",
    "criar_motor",
]

VAGAS_START = (1, 2, 4)


def criar_motor(nome: str, vagas: int | None = None, **opcoes) -> Motor:
    """Cria o motor pedido na linha de comando.

    @param nome "simulado" (MotorSimulado de motor/simulado.py, ou MotorLoteSimulado de motor/lote_simulado.py com 2
           ou 4 vagas) ou "real" (MotorReal de motor/real.py).
    @param vagas número de vagas do start (1, 2 ou 4) ou None quando não foi dado; no real, quando dado, vai como
           `vagas` ao construtor e sobrepõe a chave `vagas` da configuração.
    @param opcoes argumentos nomeados repassados ao construtor da classe escolhida.
    @return Motor instância pronta para uso.
    @throws ValueError quando `nome` não é um motor conhecido ou `vagas` está fora de 1, 2 e 4.
    @llmdoc O import é tardio para que o simulado rode sem as dependências do motor real e vice-versa.
    """
    if vagas is not None and (isinstance(vagas, bool) or vagas not in VAGAS_START):
        raise ValueError(f"vagas aceita só 1, 2 ou 4: {vagas!r}")
    if nome == "simulado":
        if vagas is not None and vagas > 1:
            from .lote_simulado import MotorLoteSimulado

            return MotorLoteSimulado(capacidade=vagas, **opcoes)
        from .simulado import MotorSimulado

        return MotorSimulado(**opcoes)
    if nome == "real":
        from .real import MotorReal

        if vagas is not None:
            opcoes["vagas"] = vagas
        return MotorReal(**opcoes)
    raise ValueError(f"motor desconhecido: {nome!r} (use 'simulado' ou 'real')")
