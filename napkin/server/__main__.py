"""Ponto de entrada do servidor HTTP do mk395.

Responsabilidades:
- Ler a linha de comando, incluindo a configuração obrigatória do residente quando o motor é real.
- Montar motor, registro de métricas e coletor de sistema, registrar as rotas dos tradutores Anthropic e OpenAI
  e as do núcleo, e servir até Ctrl+C (ou Ctrl+Break), fechando a troca do motor real com o residente, parando o
  coletor, fechando o socket e descarregando o registro na saída.

Uso: `python -m napkin.server --porta 8080 --motor simulado`.

@package napkin.server.__main__
@llmdoc Única composição das peças; nenhum outro módulo instancia motor, registro ou coletor.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys

from .metricas.registro import Registro
from .metricas.sistema import ColetorSistema
from .motor import criar_motor
from .nucleo import rotas
from .nucleo.servidor import criar_servidor
from .tradutores import anthropic, openai

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")


def ler_argumentos(argumentos: list[str] | None = None) -> argparse.Namespace:
    """Interpreta a linha de comando.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Namespace com `porta`, `endereco`, `motor`, `motor_configuracao`, `vagas`, `banco` e `silencioso`.
    @throws SystemExit Opção inválida (inclusive `--vagas` fora de 1, 2 e 4) ou configuração fornecida sem motor real
            ou ausente no modo real.
    @llmdoc Padrões do contrato: 127.0.0.1:8080 e motor simulado. O real exige configuração explícita. Sem `--vagas`
            o real usa a chave `vagas` da configuração (ausente, 1) e o simulado atende uma requisição por vez.
    """
    analisador = argparse.ArgumentParser(prog="python -m napkin.server",
                                         description="Servidor HTTP local do motor mk395.")
    analisador.add_argument("--porta", type=int, default=8080, help="porta TCP (padrão 8080)")
    analisador.add_argument("--endereco", default="127.0.0.1", help="endereço de escuta (padrão 127.0.0.1)")
    analisador.add_argument("--motor", choices=("simulado", "real"), default="simulado",
                            help="motor de inferência (padrão simulado)")
    analisador.add_argument("--motor-configuracao", help="JSON de configuração do residente no modo real")
    analisador.add_argument("--vagas", type=int, choices=(1, 2, 4),
                            help="vagas do start (1, 2 ou 4); no real sobrepõe a chave `vagas` da configuração e "
                                 "escolhe o perfil de perfis_vagas; no simulado, 2 ou 4 sobe o simulado em lote")
    analisador.add_argument("--banco", default=BANCO_PADRAO,
                            help="arquivo SQLite das métricas (padrão dados/metricas.sqlite)")
    analisador.add_argument("--silencioso", action="store_true", help="desliga o log de acesso")
    opcoes = analisador.parse_args(argumentos)
    if opcoes.motor == "real" and not opcoes.motor_configuracao:
        analisador.error("--motor real exige --motor-configuracao")
    if opcoes.motor != "real" and opcoes.motor_configuracao is not None:
        analisador.error("--motor-configuracao só pode ser usado com --motor real")
    return opcoes


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve até Ctrl+C.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo.
    @throws OSError Se a porta estiver ocupada; ErroResidente se a troca terminar fora do contrato na saída.
    @llmdoc Os tradutores registram na tabela padrão de `nucleo.rotas`, a mesma que o servidor resolve. Ctrl+C e
            Ctrl+Break (o que chega a um grupo de processo) param o servidor; na saída, o motor que tem `desligar`
            (o real) fecha a troca com o residente antes do resto, porque um residente com `manter_vivo` cuja troca
            cai no meio fica retido e só sai pelo `napkin resident --stop`.
    """
    opcoes = ler_argumentos(argumentos)
    if opcoes.motor == "real":
        motor = criar_motor(opcoes.motor, opcoes.vagas, configuracao=opcoes.motor_configuracao)
    else:
        motor = criar_motor(opcoes.motor, opcoes.vagas)
    registro = Registro(opcoes.banco)
    tabela = rotas.tabela_padrao
    anthropic.registrar_rotas(tabela)
    openai.registrar_rotas(tabela)
    coletor = ColetorSistema(registro, intervalo_s=1.0)
    servidor = criar_servidor(opcoes.endereco, opcoes.porta, motor, registro, tabela,
                              silencioso=opcoes.silencioso, fontes_sistema=coletor.fontes)
    coletor.iniciar()
    print(f"napkin.server em http://{opcoes.endereco}:{servidor.server_address[1]}/ (motor {opcoes.motor})",
          flush=True)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            desligar = getattr(motor, "desligar", None)
            if callable(desligar):
                print("napkin.server: closing the engine session (the resident keeps the weights) ...", flush=True)
                desligar()
        finally:
            coletor.parar()
            servidor.server_close()
            registro.fechar()
    return 0


if __name__ == "__main__":
    sys.exit(principal())
