"""Apoio dos testes que passam pelo servidor HTTP do pacote `llm_http_server`.

Responsabilidades:
- Montar um servidor em porta efêmera de loopback com o motor, o registro e o controlador de troca do teste.
- Montar o contexto que as rotas dos tradutores recebem, para chamá-las sem HTTP.
- Dar ao controlador de troca um controle de servidor com o estado do motor fixo.

@package tests.apoio_servidor
@llmdoc Só usa a biblioteca padrão e o pacote; nada daqui toca GPU, residente ou processo do sistema.
"""

from typing import Any

from llm_http_server.contract import Marca, SemTroca
from llm_http_server.core.routes import Rotas
from llm_http_server.core.security import Politica
from llm_http_server.core.server import ServidorInferencia, criar_servidor
from llm_http_server.translators import anthropic, openai

MARCA = Marca(nome="NAPKIN", letra="N", prefixo_armazenamento="mk395", chave_extensao="x_napkin")


def montar_servidor(motor: Any, registro: Any, troca: Any = None) -> ServidorInferencia:
    """Servidor pronto para `serve_forever`, em porta efêmera de loopback e sem log de acesso.

    @param motor motor do contrato. @param registro registro de métricas.
    @param troca controlador de troca, ou None para o servidor de um modelo só.
    @return ServidorInferencia com as rotas das duas APIs e as do painel.
    @llmdoc A fila fica em `servidor.motor`.
    """
    return criar_servidor("127.0.0.1", 0, motor=motor, registro=registro, troca=troca or SemTroca(), marca=MARCA,
                          politica=Politica.criar("127.0.0.1"), silencioso=True)


def rotas_das_apis() -> Rotas:
    """Tabela com as rotas da OpenAI e da Anthropic.

    @return Rotas
    @llmdoc Para chamar uma rota sem HTTP, com `contexto_da_rota`.
    """
    rotas = Rotas()
    openai.registrar_rotas(rotas)
    anthropic.registrar_rotas(rotas)
    return rotas


def contexto_da_rota(corpo: dict, motor: Any, troca: Any = None) -> dict[str, Any]:
    """Contexto que o servidor entrega a uma rota dos tradutores.

    @param corpo corpo JSON do pedido. @param motor motor ou fila. @param troca controlador de troca, ou None.
    @return dict com os campos lidos pelos tradutores.
    @llmdoc Registro None, porque os tradutores não o usam; o cliente nunca desiste.
    """
    return {"corpo": corpo, "cabecalhos": {}, "consulta": {}, "motor": motor, "registro": None,
            "troca": troca or SemTroca(), "marca": MARCA, "cliente_desconectou": lambda: False}


class ControleFixo:
    """Controle do servidor com um estado de motor fixo, para chamar o controlador de troca sem servidor.

    @llmdoc A reserva sempre é aceita; quem precisa da reserva de verdade vincula uma `FilaMultiplexada`.
    """

    def __init__(self, estado: dict[str, Any]) -> None:
        """Guarda o estado.

        @param estado estado do motor, no formato de `Motor.estado`.
        @return None
        @llmdoc Construtor.
        """
        self._estado = estado

    def estado(self) -> dict[str, Any]:
        """Estado do motor.

        @return dict cópia do estado dado.
        @llmdoc Contrato `ControleServidor`.
        """
        return dict(self._estado)

    def reservar_troca(self) -> bool:
        """Aceita a reserva.

        @return bool True.
        @llmdoc Contrato `ControleServidor`.
        """
        return True

    def liberar_troca(self) -> None:
        """Nada a soltar.

        @return None
        @llmdoc Contrato `ControleServidor`.
        """
