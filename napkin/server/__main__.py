"""Ponto de entrada do servidor HTTP do mk395.

Responsabilidades:
- Ler a linha de comando, incluindo a configuração obrigatória do residente quando o motor é real.
- Montar motor, registro de métricas e coletor de sistema, registrar as rotas dos tradutores Anthropic e OpenAI
  e as do núcleo, abrir a sessão do motor real antes de atender e servir até Ctrl+C (ou Ctrl+Break), fechando a
  troca do motor real com o residente, parando o coletor, fechando o socket e descarregando o registro na saída.
- Sob o `napkin serve`, sair pelo mesmo caminho com o código da troca de modelo pedida pelo `/chat`.

Uso: `python -m napkin.server --porta 8080 --motor simulado`.

@package napkin.server.__main__
@llmdoc Única composição das peças; nenhum outro módulo instancia motor, registro ou coletor.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

from .metricas.registro import Registro
from .metricas.sistema import ColetorSistema
from .motor import criar_motor
from ..troca import CODIGO_SAIDA_TROCA, VARIAVEL_LANCADOR
from .nucleo import catalogo_modelos, rotas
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
                                         description="Local HTTP server for the mk395 engine.")
    analisador.add_argument("--porta", type=int, default=8080, help="TCP port (default 8080)")
    analisador.add_argument("--endereco", default="127.0.0.1", help="listen address (default 127.0.0.1)")
    analisador.add_argument("--motor", choices=("simulado", "real"), default="simulado",
                            help="inference engine (default simulado)")
    analisador.add_argument("--motor-configuracao", help="resident configuration JSON in real mode")
    analisador.add_argument("--vagas", type=int, choices=(1, 2, 4),
                            help="startup slots (1, 2 or 4); in real mode overrides the `vagas` key of the configuration and "
                                 "picks the perfis_vagas profile; in simulated mode, 2 or 4 starts the batched simulator")
    analisador.add_argument("--banco", default=BANCO_PADRAO,
                            help="metrics SQLite file (default dados/metricas.sqlite)")
    analisador.add_argument("--silencioso", action="store_true", help="turns off the access log")
    opcoes = analisador.parse_args(argumentos)
    if opcoes.motor == "real" and not opcoes.motor_configuracao:
        analisador.error("--motor real requires --motor-configuracao")
    if opcoes.motor != "real" and opcoes.motor_configuracao is not None:
        analisador.error("--motor-configuracao can only be used with --motor real")
    return opcoes


def abrir_sessao_motor(motor) -> None:
    """Abre a sessão do motor real antes de o servidor atender, para o primeiro pedido não pagar o preparo.

    @param motor Motor real (com `iniciar_motor`).
    @return None
    @throws SystemExit Abertura falhou (a mensagem traz o erro do motor).
    @llmdoc Usa o `iniciar_motor`, o mesmo caminho do primeiro pedido e do `POST /api/motor/iniciar`. A linha de
            prontidão do servidor só sai depois disto, então quem espera por ela ou pelo `/health` só vê o servidor
            com a sessão pronta. `deferred` (a fila da GPU pediu a bancada) e `not_applicable` (troca por requisição)
            não são erro: a sessão abre no primeiro pedido, como antes, e isso é avisado.
    """
    print("napkin.server: opening the engine session (the weights are already on the GPU) ...", flush=True)
    inicio = time.perf_counter()
    resultado = motor.iniciar_motor()
    fase = resultado.get("fase")
    if fase == "ready":
        print(f"napkin.server: engine session ready in {time.perf_counter() - inicio:.1f} s", flush=True)
    elif fase == "failed":
        raise SystemExit(f"napkin.server: the engine session failed to open: {resultado.get('erro')}")
    else:
        print(f"napkin.server: the engine session will open on the first request ({resultado.get('motivo')})",
              flush=True)


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve até Ctrl+C.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo: 0, ou `CODIGO_SAIDA_TROCA` (`napkin.troca`) quando o servidor saiu para a
            troca de modelo pedida pelo `/chat` (só sob o `napkin serve`, VARIAVEL_LANCADOR).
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
    sigbreak_anterior = None
    if hasattr(signal, "SIGBREAK"):
        sigbreak_anterior = signal.signal(signal.SIGBREAK, signal.default_int_handler)
    encerramento_solicitado = threading.Event()
    primeiro_sigterm = [0.0]
    carencia_sigterm_s = 2.0
    sigterm_anterior = None
    instala_sigterm = os.name != "nt" and hasattr(signal, "SIGTERM")
    if instala_sigterm:
        def tratar_sigterm(_sinal, _quadro) -> None:
            """1º SIGTERM dispara desligamento gracioso; novo SIGTERM só força via SIG_DFL após carência de 2,0 s."""
            if not encerramento_solicitado.is_set():
                primeiro_sigterm[0] = time.monotonic()
                encerramento_solicitado.set()
                threading.Thread(target=servidor.shutdown, name="napkin-sigterm-shutdown", daemon=True).start()
            elif (time.monotonic() - primeiro_sigterm[0]) >= carencia_sigterm_s:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTERM)

        sigterm_anterior = signal.signal(signal.SIGTERM, tratar_sigterm)
    troca_pedida = threading.Event()
    if os.environ.get(VARIAVEL_LANCADOR) == "1":
        def encerrar_para_troca() -> None:
            """Marca a saída da troca e para o `serve_forever` (chamado fora da thread dele)."""
            troca_pedida.set()
            print("napkin.server: model switch requested; handing over to napkin serve ...", flush=True)
            servidor.shutdown()

        catalogo_modelos.registrar_encerramento_para_troca(encerrar_para_troca)
    try:
        try:
            if opcoes.motor == "real":
                abrir_sessao_motor(motor)
            if not encerramento_solicitado.is_set():
                print(f"napkin.server at http://{opcoes.endereco}:{servidor.server_address[1]}/ (engine {opcoes.motor})",
                      flush=True)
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
                catalogo_modelos.registrar_encerramento_para_troca(None)
                coletor.parar()
                servidor.server_close()
                registro.fechar()
    finally:
        if instala_sigterm:
            signal.signal(signal.SIGTERM, sigterm_anterior)
        if sigbreak_anterior is not None and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, sigbreak_anterior)
    return CODIGO_SAIDA_TROCA if troca_pedida.is_set() else 0


if __name__ == "__main__":
    sys.exit(principal())
