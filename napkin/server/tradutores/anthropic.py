"""Tradutor da API Anthropic Messages para o motor local do servidor mk395.

Responsabilidades:
- Registrar `POST /v1/messages` e `POST /v1/messages/count_tokens` no roteador do núcleo.
- Converter o corpo da API Anthropic (`system`, `messages`, `max_tokens`, `temperature`,
  `stop_sequences`, `stream`, `metadata`, `tools`, `tool_choice`, `thinking`) no `pedido` do motor.
- Devolver a resposta no formato Anthropic, fora de fluxo (JSON) ou em fluxo (SSE com
  `message_start`, `content_block_start`, `ping`, `content_block_delta`, `content_block_stop`,
  `message_delta` e `message_stop`).
- Responder erros no formato `{"type": "error", "error": {"type", "message"}}`.

Ferramentas (tool use):
- `tools` (ferramentas próprias, com `name`, `description` e `input_schema`) vira `ferramentas` do pedido, na forma
  do chat template (`{"type": "function", "function": {"name", "description", "parameters"}}`). Ferramentas de
  servidor da Anthropic (`type` diferente de `custom`, como `web_search_...` ou `bash_...`) são recusadas com 400.
- `tool_choice`: `auto` (ou ausente, ou nulo) passa as ferramentas; `none` não as passa ao template (mas `tools`
  continua validado, 400 se malformado); `any` vira escolha obrigatória e `tool` vira escolha específica (o motor
  força o começo da resposta com `<tool_call>`). Ferramenta específica que não está em `tools` é 400.
  `disable_parallel_tool_use: true` vira `chamada_unica`: só o primeiro `tool_use` sai, as demais chamadas são
  descartadas e o descarte vai ao `diagnostico_ferramentas` do Registro; `stop_reason` continua `tool_use`.
- Histórico estruturado: blocos `tool_use` do assistente viram `chamadas` da mensagem do assistente; cada
  `tool_result` vira uma mensagem `tool` com `id_chamada`, na ordem dos blocos (texto do usuário depois de
  resultados vira mensagem `user` seguinte). `tool_result` com `is_error` leva o prefixo `PREFIXO_ERRO_FERRAMENTA`,
  porque o template não tem campo de erro. A associação por ID é conferida (400 se não casar).
- Resposta: cada evento `chamada` do motor vira bloco `tool_use` (`id` = `toolu_` + ID do motor, `name`, `input`);
  `stop_reason` é `tool_use` quando o motor termina com motivo `chamada`. Em fluxo, o bloco sai como
  `content_block_start` (com `input: {}`), um `content_block_delta` `input_json_delta` com o JSON inteiro em
  `partial_json` e `content_block_stop`, com índices crescentes junto com os blocos de texto. Os argumentos passam
  por `serializar_argumentos` (sem `NaN` nem `Infinity`) nos dois modos; um não finito vira erro `api_error`.
  Texto gerado depois de chamadas, quando já houve texto antes, vira um bloco `text` que começa com os espaços que
  o modelo gerou antes dele.
- Blocos `thinking` e `redacted_thinking` do histórico são descartados (o template não os re-renderiza).
- Mensagens com `role` `system` dentro de `messages` (o Claude Code manda assim o contexto do ambiente) saem do
  histórico e o texto delas se junta ao campo `system`, no prompt de sistema único do template.
- Blocos `tool_addition` dessas mensagens (mudança de ferramentas no meio da conversa, betas
  `mid-conversation-tool-changes-2026-07-01` e `inline-tools-2026-09-15`) entram na lista de ferramentas do pedido,
  depois das de `tools` e na ordem em que aparecem em `messages`: `tool_definition` acrescenta a definição (a mesma
  definição repetida não muda nada; outra definição com o mesmo nome é 400) e `tool_reference` precisa nomear uma
  ferramenta de `tools`, que já está no prompt porque o motor não aplica `defer_loading`. `tool_removal` e as
  referências MCP são recusados com 400. Como o template põe as ferramentas no começo do prompt de sistema, a
  ferramenta nova muda o começo do prompt e o motor só reaproveita o prefixo até o fim das ferramentas anteriores.
- Blocos `image` com `source.type` `base64` são aceitos nas mensagens do usuário e dentro de `tool_result` (o caso do
  Claude Code, que devolve capturas de tela pela ferramenta de leitura), na ordem dos blocos, intercalados com o texto:
  a imagem é decodificada e pré-processada aqui (`motor/visao.py`, igual ao processador oficial do checkpoint) e vai
  ao motor como parte `{"tipo": "imagem", "imagem"}` do conteúdo; textos seguidos continuam unidos por linha nova, e
  a mensagem sem imagem continua com o conteúdo em texto, como antes. `source.type` `url` é recusado com 400 (o
  servidor não busca imagens pela rede), assim como `file` e qualquer outro tipo. Imagem no `system`, numa mensagem
  `system` ou no assistente, blocos `document` e vídeo são recusados com `invalid_request_error`.

Cabeçalhos `anthropic-version`, `anthropic-beta`, `x-api-key` e `authorization` são aceitos e
ignorados. Qualquer nome de modelo é atendido pelo motor local e ecoado na resposta, menos o id aposentado `mk395`,
recusado com 404 `not_found_error` (como a API oficial responde a modelo inexistente) e a lista dos ids válidos
(`catalogo_modelos.recusa_modelo_legado`).
As mensagens de erro devolvidas ao cliente são em inglês (superfície pública NAPKIN).

Raciocínio: quando o prompt abre `<think>`, o motor separa o raciocínio do modelo (o que vem antes de `</think>`) em
eventos `raciocinio`, com ou sem ferramentas, que viram um bloco `thinking` (`signature` vazio, porque o motor local
não assina) antes dos blocos `text` e `tool_use`; em fluxo, `content_block_start` com o bloco `thinking` e deltas
`thinking_delta`. Com o raciocínio desligado (`enable_thinking` falso no servidor ou no pedido, ou chamada forçada),
o template fecha o bloco `<think></think>` vazio e não há bloco `thinking` na resposta. O campo `thinking` do corpo
decide por pedido (`converter_raciocinio`): `{"type": "disabled"}` vira `enable_thinking` falso; `enabled` (com
`budget_tokens` inteiro de pelo menos 1024, só validado) e `adaptive` viram `enable_thinking` verdadeiro e são
recusados com 400 junto com `tool_choice` `any` ou `tool`; ausente, vale o padrão do motor (`enable_thinking` falso no
`MotorReal` por padrão, ou o configurado em `variaveis_template` do motor).
`count_tokens` conta com o mesmo `thinking`, para casar com o prompt da geração.

Recusa antes da geração: o pedido convertido passa por `motor.conferir_pedido` antes de abrir a resposta; a recusa
(`PedidoInvalido`, como prompt mais `max_tokens` acima do contexto) sai como 400 `invalid_request_error` em JSON,
também com `stream: true`. A recusa que o motor só pode dar depois do início (`recusa_motor`) chega como evento
`error` do fluxo, com o mesmo tipo.

Em fluxo, eventos `fase` do motor (leitura do prompt) geram `ping` adicionais, para manter a conexão viva durante
prefill longo; como o `ping` depende de evento do motor e o `message_start` só sai depois da vez na fila, o fluxo
inteiro passa também por `nucleo.manter_vivo.intercalar_manter_vivo`, que manda o comentário SSE a cada silêncio de
INTERVALO_MANTER_VIVO_S (o perfil de 1.048.576 tokens do Qwen4 tem TTFT de cerca de 27 minutos). Cada bloco de conteúdo abre quando o primeiro delta dele chega (o `thinking` antes do `text`), e um
bloco `text` vazio sai quando não há conteúdo nenhum; assim não fica bloco de texto vazio antes de um `tool_use`.

@package napkin.server.tradutores
@llmdoc Tradutor Anthropic: valida o corpo, converte blocos e ferramentas para o motor, confere o pedido no motor
        antes de responder, mapeia o motivo de fim (fim_turno→end_turn, max_tokens→max_tokens,
        parada→stop_sequence, chamada→tool_use) e emite JSON ou SSE com blocos `thinking`, `text` e `tool_use`.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterator

from ..motor.base import OrcamentoImagens, PedidoInvalido
from ..motor.ferramentas import (ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_ferramentas,
                                 validar_historico)
from ..motor.visao import ErroImagem, ImagemPreparada, imagem_de_base64
from ..nucleo.catalogo_modelos import recusa_modelo_legado, recusa_modelo_nao_servido
from ..nucleo.fila import ErroTrocaModeloEmAndamento
from ..nucleo.manter_vivo import intercalar_manter_vivo

MOTIVOS = {"fim_turno": "end_turn", "max_tokens": "max_tokens", "parada": "stop_sequence", "chamada": "tool_use"}
"""Mapeamento do motivo de fim do motor para o `stop_reason` da Anthropic."""

STATUS_ERRO = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}
"""Status HTTP de cada tipo de erro Anthropic."""

TEMPERATURA_PADRAO = 0.7
"""Temperatura padrão da API Anthropic (`0.7`) aplicada quando o corpo não traz `temperature` (ou traz `null`); ativa
a amostragem estocástica real na GPU (com semente aleatória de 64 bits se `seed` for omitido). Para decodificação
determinística bit-exata (`δ = 0`, triagem 2-planos e `DFlash2 T=8` em `B=1`), envie `temperature: 0`."""

PREFIXO_ID_FERRAMENTA = "toolu_"
"""Prefixo do `id` dos blocos `tool_use` emitidos (o motor gera a parte hexadecimal)."""

PREFIXO_ERRO_FERRAMENTA = "[tool error]\n"
"""Prefixo do conteúdo de um `tool_result` com `is_error`, já que o template não tem campo de erro."""

ESCOLHAS = {"auto": None, "any": {"tipo": "obrigatoria"}}
"""`tool_choice.type` da Anthropic → `escolha_ferramenta` do motor (None = automática; `tool` e `none` à parte)."""

BLOCOS_DE_DELTA = {"texto": "text", "raciocinio": "thinking"}
"""Evento de delta do motor → tipo do bloco Anthropic (o nome do campo do conteúdo é o próprio tipo)."""

DELTAS_SSE = {"text": "text_delta", "thinking": "thinking_delta"}
"""Tipo do bloco Anthropic → tipo do `delta` do `content_block_delta` em fluxo."""


class ErroAnthropic(Exception):
    """Erro que vira resposta no formato de erro da API Anthropic.

    @llmdoc Carrega o `type` Anthropic do erro e a mensagem legível; o status HTTP sai de STATUS_ERRO.
    """

    def __init__(self, tipo: str, mensagem: str) -> None:
        """Guarda o tipo e a mensagem do erro.

        @param tipo Tipo Anthropic do erro (chave de STATUS_ERRO).
        @param mensagem Texto legível do erro.
        @return None
        @throws ValueError Se o tipo não existir em STATUS_ERRO.
        @llmdoc Construtor simples; o tipo precisa existir em STATUS_ERRO.
        """
        super().__init__(mensagem)
        if tipo not in STATUS_ERRO:
            raise ValueError(f"unknown Anthropic error type: {tipo}")
        self.tipo = tipo
        self.mensagem = mensagem


def registrar_rotas(rotas: Any) -> None:
    """Registra as rotas da API Anthropic no roteador do núcleo.

    @param rotas Objeto ou módulo com `registrar(metodo, caminho, funcao)`.
    @return None
    @llmdoc Ponto de entrada do tradutor pedido pelo contrato do servidor.
    """
    rotas.registrar("POST", "/v1/messages", tratar_mensagens)
    rotas.registrar("POST", "/v1/messages/count_tokens", tratar_contagem)


def resposta_erro(tipo: str, mensagem: str) -> dict:
    """Monta a resposta JSON de erro no formato Anthropic.

    @param tipo Tipo Anthropic do erro.
    @param mensagem Texto legível do erro.
    @return dict Resposta do contrato do núcleo (`status`, `cabecalhos`, `json`).
    @llmdoc Usada por todas as rotas para erros fora de fluxo.
    """
    return {
        "status": STATUS_ERRO[tipo],
        "cabecalhos": {"Content-Type": "application/json"},
        "json": {"type": "error", "error": {"type": tipo, "message": mensagem}},
    }


def _bloco_sse(evento: str, dados: dict) -> str:
    """Formata um bloco SSE completo, terminado em linha vazia.

    @param evento Nome do evento SSE.
    @param dados Objeto serializado em `data`.
    @return str Bloco `event:`/`data:` pronto para o núcleo enviar.
    @llmdoc O núcleo espera cada item do iterador já como bloco SSE completo.
    """
    return f"event: {evento}\ndata: {json.dumps(dados, ensure_ascii=False)}\n\n"


def _tipo_do_bloco(bloco: Any, onde: str) -> Any:
    """Confere que o bloco é objeto e devolve o `type` dele.

    @param bloco Bloco de conteúdo Anthropic.
    @param onde Caminho do campo, para a mensagem de erro.
    @return Any Valor de `type`.
    @throws ErroAnthropic Se o bloco não for objeto.
    @llmdoc Primeiro passo de toda leitura de bloco.
    """
    if not isinstance(bloco, dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}: block must be an object")
    return bloco.get("type")


def _texto_do_bloco_text(bloco: dict, onde: str) -> str:
    """Lê o texto de um bloco `text`.

    @param bloco Bloco `text`.
    @param onde Caminho do campo, para a mensagem de erro.
    @return str Texto do bloco.
    @throws ErroAnthropic Se faltar o campo `text` em texto.
    @llmdoc Usado em `system`, nas mensagens e dentro de `tool_result`.
    """
    if not isinstance(bloco.get("text"), str):
        raise ErroAnthropic("invalid_request_error", f"{onde}: text block without a text field")
    return bloco["text"]


def _recusar_bloco(tipo: Any, onde: str) -> None:
    """Recusa um bloco que o motor não lê ali.

    @param tipo `type` do bloco.
    @param onde Caminho do campo, para a mensagem de erro.
    @return None (nunca retorna).
    @throws ErroAnthropic Sempre: mensagem clara para `image` fora do lugar, `document` e vídeo, genérica para os
            demais tipos.
    @llmdoc Ponto único da recusa de blocos. `image` só chega aqui fora das mensagens do usuário e do `tool_result`
            (no `system`, numa mensagem `system` ou no assistente).
    """
    if tipo == "image":
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}: 'image' blocks are only accepted in user messages and inside tool_result")
    if tipo == "document":
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}: 'document' blocks are not supported; the local engine reads text and images")
    if tipo in ("video", "video_url"):
        raise ErroAnthropic("invalid_request_error", f"{onde}: video is not supported; send images or text")
    raise ErroAnthropic("invalid_request_error", f"{onde}: unsupported block type: {tipo}")


def _imagem_do_bloco(bloco: dict, onde: str, orcamento: OrcamentoImagens) -> ImagemPreparada:
    """Decodifica e pré-processa a imagem de um bloco `image` com `source.type` `base64`.

    @param bloco Bloco `image`.
    @param onde Caminho do campo, para a mensagem de erro.
    @param orcamento Orçamento de tokens de imagem do pedido, conferido antes de decodificar os pixels.
    @return ImagemPreparada pronta para o prompt.
    @throws ErroAnthropic `invalid_request_error` para `source` ausente, `url` (o servidor não busca imagens pela
            rede), `file`, outro tipo, `media_type` fora dos quatro aceitos, imagem inválida (`ErroImagem`) ou recusa
            do motor pelo orçamento (`visao_ausente`, `imagem_excedida`, `contexto_excedido`, com o mesmo texto da
            conferência no motor); `api_error` quando o servidor não tem o Pillow ou o numpy.
    @llmdoc O pré-processamento é o do processador oficial do checkpoint (`visao.imagem_de_base64`): a imagem já sai
            redimensionada, com a grade e o hash de conteúdo. No `count_tokens` (`orcamento.so_contagem`) só o
            cabeçalho é lido: mesmas recusas e mesmos tokens, sem decodificar os pixels.
    """
    fonte = bloco.get("source")
    if not isinstance(fonte, dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: required field (object)")
    tipo = fonte.get("type")
    if tipo == "url":
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}.source: image URLs are not supported; the local engine does not fetch images "
                            "from the network, send the image as base64")
    if tipo != "base64":
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}.source.type: only 'base64' image sources are supported (got {tipo!r})")
    if not isinstance(fonte.get("data"), str) or not isinstance(fonte.get("media_type"), str):
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: base64 source needs media_type and data")
    try:
        return imagem_de_base64(fonte["data"], fonte["media_type"], orcamento.reservar, orcamento.so_contagem,
                                formato=orcamento.formato_visao)
    except ErroImagem as erro:
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: {erro}") from erro
    except PedidoInvalido as recusa:
        evento = recusa.evento()
        raise ErroAnthropic(_classe_erro(evento), f"engine: {evento['mensagem']}") from recusa
    except ImportError as erro:
        raise ErroAnthropic("api_error", f"{onde}: image support needs the Pillow and numpy packages on the "
                                         f"server: {erro}") from erro


def _juntar_partes(partes: list) -> str | list[dict]:
    """Monta o `conteudo` do contrato a partir dos textos e imagens de uma mensagem, na ordem.

    @param partes lista de textos (str) e imagens (`ImagemPreparada`).
    @return str | list[dict] sem imagens, os textos unidos por linha nova (o conteúdo de sempre); com imagens, a lista
            de partes `{"tipo": "texto", "texto"}` e `{"tipo": "imagem", "imagem"}`, com os textos seguidos unidos por
            linha nova.
    @llmdoc Entre texto e imagem não entra separador: o template põe a imagem colada ao texto, como no processador
            oficial.
    """
    if not any(isinstance(parte, ImagemPreparada) for parte in partes):
        return "\n".join(partes)
    saida, textos = [], []
    for parte in partes:
        if isinstance(parte, ImagemPreparada):
            if textos:
                saida.append({"tipo": "texto", "texto": "\n".join(textos)})
                textos = []
            saida.append({"tipo": "imagem", "imagem": parte})
        else:
            textos.append(parte)
    if textos:
        saida.append({"tipo": "texto", "texto": "\n".join(textos)})
    return saida


def _conteudo_tool_result(conteudo: Any, onde: str, orcamento: OrcamentoImagens) -> str | list[dict]:
    """Conteúdo de um `tool_result`: texto, ou blocos `text` e `image` na ordem.

    @param conteudo String, lista de blocos ou None.
    @param onde Caminho do campo, para a mensagem de erro.
    @param orcamento Orçamento de tokens de imagem do pedido.
    @return str | list[dict] o `conteudo` do contrato (`_juntar_partes`).
    @throws ErroAnthropic formato inválido, bloco recusado ou imagem inválida.
    @llmdoc Caso do Claude Code: a ferramenta de leitura de arquivo devolve a captura de tela num `tool_result`.
    """
    if conteudo is None:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list):
        raise ErroAnthropic("invalid_request_error", f"{onde}: expected text or a list of blocks")
    partes = []
    for posicao, bloco in enumerate(conteudo):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            partes.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "image":
            partes.append(_imagem_do_bloco(bloco, f"{onde}.{posicao}", orcamento))
        else:
            _recusar_bloco(tipo, onde)
    return _juntar_partes(partes)


def _texto_de_blocos_texto(conteudo: Any, onde: str) -> str:
    """Extrai texto de uma string ou lista de blocos `text` (usado em `system`).

    @param conteudo String ou lista de blocos.
    @param onde Nome do campo, para a mensagem de erro.
    @return str Texto concatenado.
    @throws ErroAnthropic Se houver bloco que não seja `text` ou formato inválido.
    @llmdoc Blocos `text` são unidos por linha nova; imagens são recusadas com erro claro (o prompt de sistema do
            template não leva imagem).
    """
    if conteudo is None:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list):
        raise ErroAnthropic("invalid_request_error", f"{onde}: expected text or a list of blocks")
    partes = []
    for bloco in conteudo:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo != "text":
            _recusar_bloco(tipo, onde)
        partes.append(_texto_do_bloco_text(bloco, onde))
    return "\n".join(partes)


def _conteudo_mensagem_sistema(conteudo: Any, onde: str) -> tuple[str, list[tuple[str, dict]]]:
    """Separa o texto e as adições de ferramenta de uma mensagem `system` de `messages`.

    @param conteudo Valor de `content` da mensagem (string ou lista de blocos).
    @param onde Caminho do campo, para a mensagem de erro.
    @return tuple[str, list[tuple[str, dict]]] Texto dos blocos `text`, unidos por linha nova, e cada bloco
            `tool_addition` como par (caminho do bloco, objeto `tool`), na ordem dos blocos.
    @throws ErroAnthropic Conteúdo que não é texto nem lista, `tool_addition` sem `tool` objeto, `tool_removal` ou
            qualquer outro tipo de bloco.
    @llmdoc `tool_removal` é recusado porque o motor só tem uma lista de ferramentas, no começo do prompt, e não sabe
            retirar uma ferramenta a partir de um ponto da conversa; o Claude Code não mandou esse bloco em nenhum
            transcrito conferido. O objeto `tool` é lido por `_juntar_adicoes`.
    """
    if isinstance(conteudo, str):
        return conteudo, []
    if not isinstance(conteudo, list):
        raise ErroAnthropic("invalid_request_error", f"{onde}: expected text or a list of blocks")
    textos, adicoes = [], []
    for posicao, bloco in enumerate(conteudo):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "tool_addition":
            if not isinstance(bloco.get("tool"), dict):
                raise ErroAnthropic("invalid_request_error", f"{onde}.{posicao}.tool: required field (object)")
            adicoes.append((f"{onde}.{posicao}", bloco["tool"]))
        elif tipo == "tool_removal":
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.{posicao}: tool_removal is not supported; the local engine cannot remove a "
                                "tool mid-conversation")
        else:
            _recusar_bloco(tipo, onde)
    return "\n".join(textos), adicoes


def _mensagem_assistente(blocos: list, indice: int) -> dict:
    """Converte os blocos de uma mensagem do assistente.

    @param blocos Lista `content` da mensagem.
    @param indice Índice da mensagem, para a mensagem de erro.
    @return dict `{"papel": "assistant", "conteudo"}` com `chamadas` quando houver blocos `tool_use`.
    @throws ErroAnthropic Bloco recusado ou `tool_use` sem `id`, `name` ou `input` objeto.
    @llmdoc Textos são unidos por linha nova; o template põe as chamadas depois do texto. `thinking` é descartado.
    """
    onde = f"messages.{indice}.content"
    textos, chamadas = [], []
    for bloco in blocos:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "tool_use":
            if not isinstance(bloco.get("input"), dict):
                raise ErroAnthropic("invalid_request_error", f"{onde}: tool_use block needs an object input")
            chamadas.append({"id": bloco.get("id"), "nome": bloco.get("name"), "argumentos": bloco["input"]})
        elif tipo not in ("thinking", "redacted_thinking"):
            _recusar_bloco(tipo, onde)
    mensagem = {"papel": "assistant", "conteudo": "\n".join(textos)}
    if chamadas:
        mensagem["chamadas"] = chamadas
    return mensagem


def _mensagens_usuario(blocos: list, indice: int, orcamento: OrcamentoImagens) -> list[dict]:
    """Converte os blocos de uma mensagem do usuário em mensagens `tool` e `user`, na ordem dos blocos.

    @param blocos Lista `content` da mensagem.
    @param indice Índice da mensagem, para a mensagem de erro.
    @param orcamento Orçamento de tokens de imagem do pedido.
    @return list[dict] Uma mensagem `tool` por `tool_result` e uma `user` por trecho de blocos `text` e `image`
            seguidos; com imagem, o conteúdo é a lista de partes de `_juntar_partes`.
    @throws ErroAnthropic Bloco recusado (`document`, vídeo, tipo desconhecido) ou imagem inválida.
    @llmdoc Mensagem sem nenhum bloco vira uma mensagem `user` vazia, como antes da chamada de ferramentas. O
            `tool_result` com `is_error` leva o prefixo de erro no começo do primeiro texto (ou numa parte de texto
            própria quando começa por imagem).
    """
    onde = f"messages.{indice}.content"
    saida, partes = [], []
    for posicao, bloco in enumerate(blocos):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            partes.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "image":
            partes.append(_imagem_do_bloco(bloco, f"{onde}.{posicao}", orcamento))
        elif tipo == "tool_result":
            if partes:
                saida.append({"papel": "user", "conteudo": _juntar_partes(partes)})
                partes = []
            resultado = _conteudo_tool_result(bloco.get("content"), f"{onde}.tool_result", orcamento)
            if bloco.get("is_error"):
                if isinstance(resultado, str):
                    resultado = PREFIXO_ERRO_FERRAMENTA + resultado
                elif resultado[0]["tipo"] == "texto":
                    resultado[0] = {"tipo": "texto", "texto": PREFIXO_ERRO_FERRAMENTA + resultado[0]["texto"]}
                else:
                    resultado.insert(0, {"tipo": "texto", "texto": PREFIXO_ERRO_FERRAMENTA})
            saida.append({"papel": "tool", "conteudo": resultado, "id_chamada": bloco.get("tool_use_id")})
        else:
            _recusar_bloco(tipo, onde)
    if partes or not saida:
        saida.append({"papel": "user", "conteudo": _juntar_partes(partes)})
    return saida


def converter_mensagens(mensagens: Any,
                        orcamento: OrcamentoImagens) -> tuple[list[dict], list[str], list[tuple[str, dict]]]:
    """Converte `messages` da Anthropic na lista `mensagens` do motor e separa as mensagens de sistema.

    @param mensagens Valor do campo `messages` do corpo.
    @param orcamento Orçamento de tokens de imagem do pedido (`OrcamentoImagens` do motor da rota): as imagens são
           lidas em ordem e a recusa sai antes de decodificar a que passaria do limite.
    @return tuple[list[dict], list[str], list[tuple[str, dict]]] Mensagens do contrato do motor (`user`, `assistant`
            com `chamadas`, `tool` com `id_chamada`); na ordem em que vieram, os textos das mensagens `system`; e os
            blocos `tool_addition` dessas mensagens como pares (caminho do bloco, objeto `tool`).
    @throws ErroAnthropic Se a lista for vazia, sem nenhuma mensagem `user` ou `assistant`, um papel for inválido, um
            bloco for recusado (numa mensagem `system`, tudo o que não é `text` nem `tool_addition`) ou um
            `tool_result` não corresponder a um `tool_use` pendente.
    @llmdoc Papéis aceitos: user, assistant e system. O Claude Code manda o contexto do ambiente como mensagem
            `system` dentro de `messages`; o template do motor só tem um prompt de sistema, no começo, então o texto
            dessas mensagens sai à parte e `sistema_do_pedido` o junta ao campo `system`. As adições de ferramenta
            saem à parte pelo mesmo motivo e `converter_ferramentas` as junta às de `tools`. A associação por ID é a
            de `ferramentas.validar_historico`.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise ErroAnthropic("invalid_request_error", "messages: must be a non-empty list")
    convertidas = []
    textos_sistema = []
    adicoes = []
    for indice, mensagem in enumerate(mensagens):
        if not isinstance(mensagem, dict):
            raise ErroAnthropic("invalid_request_error", f"messages.{indice}: must be an object")
        papel = mensagem.get("role")
        if papel == "system":
            texto, adicoes_da_mensagem = _conteudo_mensagem_sistema(mensagem.get("content"),
                                                                    f"messages.{indice}.content")
            textos_sistema.append(texto)
            adicoes.extend(adicoes_da_mensagem)
            continue
        if papel not in ("user", "assistant"):
            raise ErroAnthropic("invalid_request_error",
                                f"messages.{indice}.role: use 'user', 'assistant' or 'system'")
        conteudo = mensagem.get("content")
        if isinstance(conteudo, str):
            convertidas.append({"papel": papel, "conteudo": conteudo})
        elif isinstance(conteudo, list):
            if papel == "assistant":
                convertidas.append(_mensagem_assistente(conteudo, indice))
            else:
                convertidas.extend(_mensagens_usuario(conteudo, indice, orcamento))
        else:
            raise ErroAnthropic("invalid_request_error", f"messages.{indice}.content: expected text or a list of blocks")
    try:
        validar_historico(convertidas)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"messages: {erro}") from erro
    if not convertidas:
        raise ErroAnthropic("invalid_request_error", "messages: needs at least one 'user' or 'assistant' message")
    return convertidas, textos_sistema, adicoes


def sistema_do_pedido(corpo: dict, textos_sistema: list[str]) -> str:
    """Monta o prompt de sistema do motor com o campo `system` e as mensagens `system` de `messages`.

    @param corpo Corpo JSON da requisição.
    @param textos_sistema Textos das mensagens `system`, na ordem de `messages` (de `converter_mensagens`).
    @return str O `system` do corpo seguido de cada texto de mensagem `system`, separados por linha em branco; partes
            vazias saem.
    @throws ErroAnthropic Se `system` tiver formato inválido ou bloco que não seja `text`.
    @llmdoc Usado na geração e no `count_tokens`, para a contagem casar com o prompt gerado.
    """
    partes = [_texto_de_blocos_texto(corpo.get("system"), "system"), *textos_sistema]
    return "\n\n".join(parte for parte in partes if parte.strip())


def _ferramenta_do_corpo(ferramenta: Any, onde: str) -> dict:
    """Converte uma definição de ferramenta Anthropic (item de `tools` ou `definition` de `tool_addition`).

    @param ferramenta Definição com `name`, `description` e `input_schema`.
    @param onde Caminho do campo, para a mensagem de erro.
    @return dict Ferramenta na forma de `ferramenta_template`.
    @throws ErroAnthropic Definição que não é objeto, ferramenta de servidor (`type` diferente de `custom`) ou
            `input_schema` ausente.
    @llmdoc Campos que não mudam o prompt (`cache_control`, `defer_loading`, `eager_input_streaming`) ficam de fora;
            nome e descrição são validados depois por `preparar_ferramentas`.
    """
    tipo = _tipo_do_bloco(ferramenta, onde)
    if tipo not in (None, "custom"):
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}: '{tipo}' tools (run by Anthropic) are not supported")
    if not isinstance(ferramenta.get("input_schema"), dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}.input_schema: required field (object)")
    return ferramenta_template(ferramenta.get("name"), ferramenta.get("description"), ferramenta["input_schema"])


def _json_canonico(valor: Any) -> str:
    """Serializa um valor JSON numa forma única, para comparar definições respeitando o tipo.

    @param valor Valor JSON (a ferramenta na forma de `ferramenta_template`).
    @return str JSON com chaves ordenadas e sem escape de não ASCII.
    @llmdoc A comparação direta por `==` do Python confunde `true` com `1` e `false` com `0` (e `1` com `1.0`); a
            serialização distingue esses tipos, como o template, que serializa a ferramenta com `tojson`.
    """
    return json.dumps(valor, sort_keys=True, ensure_ascii=False)


def _juntar_adicoes(lista: list[dict], declaradas: set, adicoes: list[tuple[str, dict]]) -> None:
    """Acrescenta à lista de ferramentas as adições das mensagens `system`, na ordem de `messages`.

    @param lista Ferramentas de `tools` já convertidas (alterada no lugar).
    @param declaradas Nomes declarados em `tools`.
    @param adicoes Pares (caminho do bloco, objeto `tool`) de `converter_mensagens`.
    @return None
    @throws ErroAnthropic `tool_reference` com nome fora de `tools`, `tool.type` que não é `tool_reference` nem
            `tool_definition`, definição inválida ou definição diferente para um nome que já está na lista.
    @llmdoc Semântica da API (`tools` nunca muda; a adição vale dali em diante) reduzida ao que o template tem: uma
            lista única de ferramentas no começo do prompt. `tool_reference` só confirma que o nome está em `tools`
            (o motor já põe no prompt todas as de `tools`, inclusive as `defer_loading`). `tool_definition` com nome
            novo entra no fim da lista; com a mesma definição de uma ferramenta já presente, não muda nada (a API diz
            que reenviar a mesma definição é inócuo, e o Claude Code já mandou a mesma ferramenta em `tools` e num
            `tool_addition` do mesmo pedido); com outra definição, é 400, porque o motor não troca a definição a
            partir de um ponto da conversa. A comparação é na forma do template, a que chega ao prompt,
            serializada por `_json_canonico` para `true` e `1` não passarem por iguais.
    """
    por_nome = {ferramenta["function"]["name"]: ferramenta for ferramenta in lista
                if isinstance(ferramenta["function"].get("name"), str)}
    for onde, ferramenta in adicoes:
        tipo = ferramenta.get("type")
        if tipo == "tool_reference":
            nome = ferramenta.get("name")
            if not isinstance(nome, str) or nome not in declaradas:
                raise ErroAnthropic("invalid_request_error",
                                    f"{onde}.tool.name: tool_reference must name a tool declared in tools: "
                                    f"{nome!r}")
            continue
        if tipo != "tool_definition":
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.tool.type: use 'tool_reference' or 'tool_definition' (got {tipo!r})")
        nova = _ferramenta_do_corpo(ferramenta.get("definition"), f"{onde}.tool.definition")
        try:
            validar_ferramentas([nova])
        except ValueError as erro:
            raise ErroAnthropic("invalid_request_error", f"{onde}.tool.definition: {erro}") from erro
        nome = nova["function"]["name"]
        existente = por_nome.get(nome)
        if existente is None:
            lista.append(nova)
            por_nome[nome] = nova
        elif _json_canonico(existente) != _json_canonico(nova):
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.tool.definition: tool {nome!r} already exists with a different definition; "
                                "the local engine cannot replace a definition mid-conversation")


def converter_ferramentas(corpo: dict, adicoes: list[tuple[str, dict]]) -> dict:
    """Converte `tools`, as adições das mensagens `system` e `tool_choice` nos campos `ferramentas`,
    `escolha_ferramenta` e `chamada_unica` do pedido.

    @param corpo Corpo JSON da requisição.
    @param adicoes Blocos `tool_addition` de `converter_mensagens`, como pares (caminho do bloco, objeto `tool`).
    @return dict Campos a acrescentar ao pedido (vazio sem ferramentas ou com `tool_choice` `none`).
    @throws ErroAnthropic `tools` malformado, ferramenta de servidor, adição inválida (`_juntar_adicoes`),
            `tool_choice` inválido (inclusive `disable_parallel_tool_use` que não é booleano), escolha que exige
            ferramentas sem nenhuma ferramenta ou ferramenta específica fora da lista.
    @llmdoc Lista `tools` vazia equivale a não mandar ferramentas e `tool_choice` nulo equivale a `auto`. A lista do
            pedido é `tools` seguida das ferramentas novas das adições, na ordem de `messages`. Ela é validada
            sempre, inclusive com `none`, pela mesma `preparar_ferramentas` do motor, para o erro sair como 400 antes
            de chamar o motor; só depois o `none` descarta as ferramentas. `disable_parallel_tool_use` verdadeiro
            vira `chamada_unica`.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise ErroAnthropic("invalid_request_error", "tools: must be a list")
    lista = [_ferramenta_do_corpo(ferramenta, f"tools.{indice}") for indice, ferramenta in enumerate(ferramentas or [])]
    declaradas = {ferramenta["function"]["name"] for ferramenta in lista
                  if isinstance(ferramenta["function"].get("name"), str)}
    _juntar_adicoes(lista, declaradas, adicoes)
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None:
        escolha_bruta = {"type": "auto"}
    if not isinstance(escolha_bruta, dict) or escolha_bruta.get("type") not in ("auto", "any", "tool", "none"):
        raise ErroAnthropic("invalid_request_error", "tool_choice: type must be auto, any, tool or none")
    sem_paralelas = escolha_bruta.get("disable_parallel_tool_use", False)
    if not isinstance(sem_paralelas, bool):
        raise ErroAnthropic("invalid_request_error", "tool_choice.disable_parallel_tool_use: must be a boolean")
    campos = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"tools: {erro}") from erro
    if escolha_bruta["type"] == "none":
        return {}
    if escolha_bruta["type"] == "tool":
        escolha = {"tipo": "especifica", "nome": escolha_bruta.get("name")}
    else:
        escolha = ESCOLHAS[escolha_bruta["type"]]
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
    if lista and sem_paralelas:
        campos["chamada_unica"] = True
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"tool_choice: {erro}") from erro
    return campos


def converter_raciocinio(thinking: Any, forcada: bool) -> dict:
    """Traduz o campo `thinking` do corpo nas variáveis do chat template do pedido.

    @param thinking Valor do campo `thinking` do corpo (objeto com `type`), ou None quando ausente.
    @param forcada verdadeiro quando o pedido força a chamada (`tool_choice` `any` ou `tool`).
    @return dict `{"variaveis_template": {"enable_thinking": bool}}`, ou vazio quando o corpo não traz `thinking`
            (mantém o padrão do servidor).
    @throws ErroAnthropic `thinking` que não é objeto, `type` fora de `disabled`/`enabled`/`adaptive`, `enabled` sem
            `budget_tokens` inteiro de pelo menos 1024, ou raciocínio ligado junto com chamada forçada.
    @llmdoc O template do checkpoint só tem a chave `enable_thinking` (falso fecha `<think>` vazio no prompt de
            geração); não há orçamento de tokens no template, então `budget_tokens` é só validado como na API
            oficial e não muda o prompt. `adaptive` (o modelo decide) liga, como o padrão do template. A chamada
            forçada já desliga o raciocínio no motor (`raciocinio_aberto` falso), por isso `enabled` e `adaptive` com
            ela são recusados, como a API oficial e como o `chat_completions` da OpenAI deste servidor fazem; com
            `disabled` ela é aceita.
    """
    if thinking is None:
        return {}
    if not isinstance(thinking, dict):
        raise ErroAnthropic("invalid_request_error", "thinking: must be an object with a type field")
    tipo = thinking.get("type")
    if tipo == "disabled":
        return {"variaveis_template": {"enable_thinking": False}}
    if tipo not in ("enabled", "adaptive"):
        raise ErroAnthropic("invalid_request_error", "thinking.type: use 'enabled', 'disabled' or 'adaptive'")
    if tipo == "enabled":
        orcamento = thinking.get("budget_tokens")
        if isinstance(orcamento, bool) or not isinstance(orcamento, int) or orcamento < 1024:
            raise ErroAnthropic("invalid_request_error",
                                "thinking.budget_tokens: must be an integer greater than or equal to 1024")
    if forcada:
        raise ErroAnthropic("invalid_request_error",
                            "thinking: tool_choice any or tool forces the tool call and turns thinking off; "
                            "use thinking disabled or tool_choice auto")
    return {"variaveis_template": {"enable_thinking": True}}


def _modelo_do_corpo(corpo: dict) -> str:
    """Lê e confere o campo `model` do corpo.

    @param corpo Corpo JSON da requisição, já conferido como objeto.
    @return str Nome do modelo pedido, que a resposta ecoa.
    @throws ErroAnthropic `invalid_request_error` (400) quando `model` falta ou não é texto; `not_found_error` (404)
            quando é o id aposentado `mk395`.
    @llmdoc Usado por `/v1/messages` e por `/v1/messages/count_tokens`, para as duas rotas recusarem o id antigo com
            a mesma mensagem (`recusa_modelo_legado`, com os ids válidos).
    """
    modelo = corpo.get("model")
    if not isinstance(modelo, str) or not modelo:
        raise ErroAnthropic("invalid_request_error", "model: required field")
    recusa = recusa_modelo_legado(modelo)
    if recusa is not None:
        raise ErroAnthropic("not_found_error", recusa)
    return modelo


def _conferir_modelo_servido(corpo: Any, motor: Any, controlador: Any = None) -> None:
    """Recusa o pedido de outro modelo num servidor de modelo único.

    @param corpo Corpo JSON da requisição.
    @param motor Motor do servidor.
    @param controlador Controlador da troca do contexto (`controlador_modelos`), ou None para o catálogo padrão.
    @return None
    @throws ErroAnthropic `not_found_error` (404) com a mensagem de `recusa_modelo_nao_servido`.
    @llmdoc Chamado por `/v1/messages` e `/v1/messages/count_tokens` depois da conferência do corpo.
    """
    recusa = recusa_modelo_nao_servido(corpo.get("model"), motor, controlador) if isinstance(corpo, dict) else None
    if recusa is not None:
        raise ErroAnthropic("not_found_error", recusa)


def converter_corpo(corpo: Any, orcamento: OrcamentoImagens) -> dict:
    """Valida o corpo de `POST /v1/messages` e monta o `pedido` do motor.

    @param corpo Corpo JSON já decodificado pelo núcleo.
    @param orcamento Orçamento de tokens de imagem do pedido (ver `converter_mensagens`).
    @return dict Pedido no formato do contrato do motor (com `ferramentas`, `escolha_ferramenta` e
            `variaveis_template` quando houver).
    @throws ErroAnthropic Se faltar campo obrigatório, algum valor for inválido ou `model` for o id aposentado `mk395`.
    @llmdoc `metadata` e campos desconhecidos são aceitos e ignorados. As mensagens são convertidas antes das
            ferramentas, porque os blocos `tool_addition` das mensagens `system` entram na lista de ferramentas.
            `thinking` vira `variaveis_template` por `converter_raciocinio`, que precisa saber se as ferramentas forçam
            a chamada.
    """
    if not isinstance(corpo, dict):
        raise ErroAnthropic("invalid_request_error", "request body must be a JSON object")
    modelo = _modelo_do_corpo(corpo)
    max_tokens = corpo.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ErroAnthropic("invalid_request_error", "max_tokens: must be an integer greater than zero")
    temperatura = corpo.get("temperature")
    if temperatura is None:
        temperatura = TEMPERATURA_PADRAO
    if isinstance(temperatura, bool) or not isinstance(temperatura, (int, float)) or not 0 <= temperatura <= 1:
        raise ErroAnthropic("invalid_request_error", "temperature: must be a number between 0 and 1")
    top_p = corpo.get("top_p")
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
            raise ErroAnthropic("invalid_request_error", "top_p: must be a number in (0, 1]")
        top_p = float(top_p)
    top_k = corpo.get("top_k")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 0xFFFFFFFF):
            raise ErroAnthropic("invalid_request_error", "top_k: must be an integer between 0 and 4294967295")
    seed = corpo.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ErroAnthropic("invalid_request_error", "seed: must be an integer")
    parar = corpo.get("stop_sequences") or []
    if not isinstance(parar, list) or not all(isinstance(item, str) for item in parar):
        raise ErroAnthropic("invalid_request_error", "stop_sequences: must be a list of strings")
    mensagens, textos_sistema, adicoes = converter_mensagens(corpo.get("messages"), orcamento)
    ferramentas = converter_ferramentas(corpo, adicoes)
    pedido = {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "sistema": sistema_do_pedido(corpo, textos_sistema),
        "mensagens": mensagens,
        "max_tokens": max_tokens,
        "temperatura": float(temperatura),
        "parar": parar,
        "modelo": modelo,
        **ferramentas,
        **converter_raciocinio(corpo.get("thinking"), "escolha_ferramenta" in ferramentas),
    }
    if top_p is not None:
        pedido["top_p"] = top_p
    if top_k is not None:
        pedido["top_k"] = top_k
    if seed is not None:
        pedido["seed"] = seed
    return pedido


def _sequencia_parada(evento_fim: dict, parar: list[str]) -> str | None:
    """Descobre qual sequência de parada encerrou a geração.

    @param evento_fim Evento `fim` do motor.
    @param parar Lista `stop_sequences` do pedido.
    @return str|None Sequência casada, ou None quando o motivo não é `parada` ou não dá para saber.
    @llmdoc Usa `sequencia_parada` do evento se o motor informar; com uma única sequência, é ela.
    """
    if evento_fim.get("motivo") != "parada":
        return None
    informada = evento_fim.get("sequencia_parada")
    if isinstance(informada, str):
        return informada
    if len(parar) == 1:
        return parar[0]
    return None


def _uso(inicio: dict, tokens_saida: int) -> dict:
    """Monta o objeto `usage` da Anthropic a partir do evento `inicio`.

    @param inicio Evento `inicio` do motor.
    @param tokens_saida Tokens gerados até agora.
    @return dict `input_tokens` (prompt novo), `output_tokens` e `cache_read_input_tokens`.
    @llmdoc Na semântica Anthropic, `input_tokens` exclui os tokens lidos do cache.
    """
    prompt = int(inicio.get("tokens_prompt", 0))
    reaproveitados = int(inicio.get("tokens_reaproveitados", 0))
    return {
        "input_tokens": prompt - reaproveitados,
        "output_tokens": tokens_saida,
        "cache_read_input_tokens": reaproveitados,
    }


def _classe_erro(evento: dict) -> str:
    """Classe de erro Anthropic de um evento `erro` do motor.

    @param evento Evento `erro` do contrato.
    @return str `invalid_request_error` (400) com `pedido_invalido`, `overloaded_error` (529) com `troca_modelo`
            (fila reservada para troca de modelo ou de perfil), `api_error` nos demais.
    @llmdoc Vale antes e depois do `inicio`: a recusa limpa do motor (`recusa_motor`) chega depois dele. A troca usa
            `overloaded_error`, o tipo da API Anthropic para indisponibilidade passageira que o cliente repete.
    """
    if evento.get("pedido_invalido") is True:
        return "invalid_request_error"
    return "overloaded_error" if evento.get("troca_modelo") is True else "api_error"


def conferir_no_motor(motor: Any, pedido: dict) -> None:
    """Confere o pedido no motor antes de abrir a resposta.

    @param motor Motor do contrato (`conferir_pedido`).
    @param pedido Pedido já convertido.
    @return None quando o pedido cabe no motor.
    @throws ErroAnthropic `invalid_request_error` (400) para `PedidoInvalido`, com a mesma mensagem do evento `erro`
            que `gerar` daria; `overloaded_error` (529) com a fila reservada para troca de modelo ou de perfil;
            `api_error` para qualquer outra falha da conferência.
    @llmdoc Chamada fora e dentro de fluxo, antes do 200: é o que faz a recusa por contexto sair como 400 JSON também
            com `stream: true`.
    """
    try:
        motor.conferir_pedido(pedido)
    except PedidoInvalido as recusa:
        evento = recusa.evento()
        raise ErroAnthropic(_classe_erro(evento), f"engine: {evento['mensagem']}") from recusa
    except ErroTrocaModeloEmAndamento as troca:
        raise ErroAnthropic("overloaded_error", f"engine: {troca}") from troca
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}") from erro


def _primeiro_evento(eventos: Iterator[dict]) -> dict:
    """Lê o evento `inicio` que abre a geração do motor.

    @param eventos Iterador devolvido por `motor.gerar`.
    @return dict Evento `inicio`.
    @throws ErroAnthropic Se o motor devolver erro ou encerrar sem `inicio`; `invalid_request_error` (400) quando o
        erro vem com `pedido_invalido` (recusa do motor antes de abrir a troca), `api_error` nos demais.
    @llmdoc O `inicio` é necessário antes de `message_start`, que já leva `input_tokens`.
    """
    for evento in eventos:
        tipo = evento.get("tipo")
        if tipo == "inicio":
            return evento
        if tipo == "erro":
            raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
        if tipo == "fase":
            continue
        raise ErroAnthropic("api_error", f"engine: unexpected event before the start: {tipo}")
    raise ErroAnthropic("api_error", "engine: ended without a start event")


def _mensagem_base(pedido: dict, conteudo: list, uso: dict) -> dict:
    """Monta o objeto `message` comum ao fluxo e à resposta JSON.

    @param pedido Pedido enviado ao motor (traz `id` e `modelo`).
    @param conteudo Lista de blocos de conteúdo.
    @param uso Objeto `usage`.
    @return dict Mensagem Anthropic com `stop_reason` e `stop_sequence` nulos.
    @llmdoc O modelo ecoado é o nome pedido pelo cliente.
    """
    return {
        "id": pedido["id"],
        "type": "message",
        "role": "assistant",
        "model": pedido["modelo"],
        "content": conteudo,
        "stop_reason": None,
        "stop_sequence": None,
        "usage": uso,
    }


def _motivo_anthropic(evento_fim: dict) -> str:
    """Traduz o motivo do evento `fim` para o `stop_reason`.

    @param evento_fim Evento `fim` do motor.
    @return str `stop_reason` da Anthropic.
    @throws ErroAnthropic Motivo desconhecido.
    @llmdoc Usado pela resposta JSON e pelo fluxo.
    """
    motivo = evento_fim.get("motivo")
    if motivo not in MOTIVOS:
        raise ErroAnthropic("api_error", f"engine: unknown finish reason: {motivo}")
    return MOTIVOS[motivo]


def _bloco_tool_use(evento: dict, entrada: dict) -> dict:
    """Monta o bloco `tool_use` de um evento `chamada` do motor.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @param entrada Valor de `input` (os argumentos na resposta JSON; `{}` no `content_block_start` do fluxo).
    @return dict Bloco `{"type": "tool_use", "id", "name", "input"}`.
    @llmdoc O `id` é `toolu_` mais o ID hexadecimal do motor.
    """
    return {"type": "tool_use", "id": PREFIXO_ID_FERRAMENTA + evento["id"], "name": evento["nome"], "input": entrada}


def _bloco_vazio(tipo_bloco: str) -> dict:
    """Monta um bloco `text` ou `thinking` vazio.

    @param tipo_bloco `text` ou `thinking` (valores de BLOCOS_DE_DELTA).
    @return dict `{"type": "text", "text": ""}` ou `{"type": "thinking", "thinking": "", "signature": ""}`.
    @llmdoc O motor local não assina o raciocínio, por isso `signature` vai vazio; os blocos `thinking` que o cliente
            devolver no histórico são descartados na conversão das mensagens.
    """
    if tipo_bloco == "thinking":
        return {"type": "thinking", "thinking": "", "signature": ""}
    return {"type": "text", "text": ""}


def tratar_mensagens(contexto: dict) -> dict:
    """Atende `POST /v1/messages`, em fluxo ou fora de fluxo.

    @param contexto Contexto do núcleo (`corpo`, `cabecalhos`, `consulta`, `motor`, `registro`).
    @return dict Resposta JSON ou SSE no contrato do núcleo.
    @llmdoc Cabeçalhos de versão, beta e autenticação são ignorados; erros saem no formato Anthropic. O pedido é
            conferido no motor (`conferir_no_motor`) antes de escolher entre JSON e SSE. Em fluxo, o comentário SSE
            de `intercalar_manter_vivo` cobre os silêncios que o `ping` não cobre: a espera na fila do núcleo antes do
            `message_start` e uma linha de prefill mais longa que o intervalo.
    """
    motor = contexto["motor"]
    try:
        pedido = converter_corpo(contexto.get("corpo"), OrcamentoImagens(motor))
        _conferir_modelo_servido(contexto.get("corpo"), motor, contexto.get("controlador_modelos"))
        conferir_no_motor(motor, pedido)
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)
    if contexto["corpo"].get("stream") is True:
        return {
            "status": 200,
            "cabecalhos": {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            "sse": intercalar_manter_vivo(gerar_fluxo(motor, pedido)),
        }
    try:
        return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": gerar_resposta(motor, pedido)}
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)


def gerar_resposta(motor: Any, pedido: dict) -> dict:
    """Consome o motor inteiro e devolve a mensagem Anthropic fora de fluxo.

    @param motor Motor do contrato (`gerar`).
    @param pedido Pedido já convertido.
    @return dict Mensagem completa com `content` (blocos `thinking`, `text` e `tool_use` na ordem), `stop_reason`,
            `stop_sequence` e `usage`.
    @throws ErroAnthropic Se o motor emitir erro, lançar exceção ou não terminar com `fim`, ou se os argumentos de
            uma chamada tiverem número não finito (`serializar_argumentos`).
    @llmdoc Deltas seguidos do mesmo tipo formam um bloco: `raciocinio` vira `thinking` e `texto` vira `text`; cada
            `chamada` fecha o bloco aberto e abre um `tool_use`. Sem conteúdo nenhum, a resposta traz um único
            bloco `text` vazio.
    """
    try:
        eventos = iter(motor.gerar(pedido))
        inicio = _primeiro_evento(eventos)
        conteudo = []
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if conteudo and conteudo[-1]["type"] == tipo_bloco:
                    conteudo[-1][tipo_bloco] += delta
                else:
                    conteudo.append(_bloco_vazio(tipo_bloco) | {tipo_bloco: delta})
            elif tipo == "chamada":
                # O núcleo serializa o `input` sem `allow_nan=False`; a conferência fica aqui, como no fluxo.
                serializar_argumentos(evento["argumentos"])
                conteudo.append(_bloco_tool_use(evento, evento["argumentos"]))
            elif tipo == "fim":
                motivo = _motivo_anthropic(evento)
                mensagem = _mensagem_base(pedido, conteudo or [_bloco_vazio("text")],
                                          _uso(inicio, int(evento.get("tokens_saida", 0))))
                mensagem["stop_reason"] = motivo
                mensagem["stop_sequence"] = _sequencia_parada(evento, pedido["parar"])
                return mensagem
            elif tipo == "erro":
                raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
    except ErroAnthropic:
        raise
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}") from erro
    raise ErroAnthropic("api_error", "engine: ended without an end event")


def gerar_fluxo(motor: Any, pedido: dict) -> Iterator[str]:
    """Produz os blocos SSE da API Anthropic a partir dos eventos do motor.

    @param motor Motor do contrato (`gerar`).
    @param pedido Pedido já convertido.
    @return Iterator[str] Blocos SSE: message_start, ping, blocos de conteúdo (content_block_start,
            content_block_delta*, content_block_stop) com índices crescentes, message_delta e message_stop; ou um
            evento `error` em falha.
    @llmdoc Gerador preguiçoso: o motor só é chamado quando o núcleo começa a enviar. Falha do motor depois do 200
            (inclusive a recusa `recusa_motor`) vira `event: error` no formato Anthropic e encerra o fluxo. Cada bloco
            (`thinking` para os eventos `raciocinio`, `text` para os eventos `texto`) abre no primeiro delta dele e
            fecha quando chega delta de outro tipo ou uma chamada. Sem conteúdo nenhum, sai um bloco de texto vazio
            antes do `message_delta`.
    """
    try:
        eventos = iter(motor.gerar(pedido))
        inicio = _primeiro_evento(eventos)
        mensagem = _mensagem_base(pedido, [], _uso(inicio, 0))
        yield _bloco_sse("message_start", {"type": "message_start", "message": mensagem})
        indice, aberto = -1, None
        yield _bloco_sse("ping", {"type": "ping"})
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "fase":
                yield _bloco_sse("ping", {"type": "ping"})
            elif tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if aberto != tipo_bloco:
                    if aberto is not None:
                        yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                    indice, aberto = indice + 1, tipo_bloco
                    yield _bloco_sse("content_block_start", {
                        "type": "content_block_start", "index": indice, "content_block": _bloco_vazio(tipo_bloco),
                    })
                yield _bloco_sse("content_block_delta", {
                    "type": "content_block_delta", "index": indice,
                    "delta": {"type": DELTAS_SSE[tipo_bloco], tipo_bloco: delta},
                })
            elif tipo == "chamada":
                argumentos_json = serializar_argumentos(evento["argumentos"])
                if aberto is not None:
                    yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                    aberto = None
                indice += 1
                yield _bloco_sse("content_block_start", {
                    "type": "content_block_start", "index": indice, "content_block": _bloco_tool_use(evento, {}),
                })
                yield _bloco_sse("content_block_delta", {
                    "type": "content_block_delta", "index": indice,
                    "delta": {"type": "input_json_delta", "partial_json": argumentos_json},
                })
                yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
            elif tipo == "fim":
                motivo = _motivo_anthropic(evento)
                if indice < 0:
                    indice, aberto = 0, "text"
                    yield _bloco_sse("content_block_start", {
                        "type": "content_block_start", "index": 0, "content_block": _bloco_vazio("text"),
                    })
                if aberto is not None:
                    yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                yield _bloco_sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": motivo, "stop_sequence": _sequencia_parada(evento, pedido["parar"])},
                    "usage": {"output_tokens": int(evento.get("tokens_saida", 0))},
                })
                yield _bloco_sse("message_stop", {"type": "message_stop"})
                return
            elif tipo == "erro":
                raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
        raise ErroAnthropic("api_error", "engine: ended without an end event")
    except ErroAnthropic as erro:
        yield _bloco_sse("error", {"type": "error", "error": {"type": erro.tipo, "message": erro.mensagem}})
    except Exception as erro:
        yield _bloco_sse("error", {"type": "error", "error": {
            "type": "api_error", "message": f"engine: {type(erro).__name__}: {erro}",
        }})


def tratar_contagem(contexto: dict) -> dict:
    """Atende `POST /v1/messages/count_tokens`.

    @param contexto Contexto do núcleo (`corpo`, `motor`...).
    @return dict Resposta JSON `{"input_tokens": n}` ou erro Anthropic.
    @llmdoc Converte `system`, `messages` (inclusive os blocos `tool_addition` das mensagens `system` e as imagens),
            `tools`, `tool_choice` e `thinking` como em /v1/messages e usa `motor.contar_tokens` com as ferramentas, a
            escolha (sem elas quando `tool_choice` é `none`) e as variáveis do template, para a contagem incluir o
            prefixo forçado de `any`/`tool` que a geração acrescenta e casar com o prompt da geração também com
            `thinking` desligado. Cada imagem conta os tokens expandidos (`<|vision_start|>`, N_patches/4
            `<|image_pad|>` e `<|vision_end|>`), lidos só do cabeçalho dela (`OrcamentoImagens` com `so_contagem`),
            sem decodificar os pixels. A recusa do motor (`PedidoInvalido`, por exemplo o motor simulado,
            que não lê imagem) sai como 400.
    """
    corpo = contexto.get("corpo")
    try:
        if not isinstance(corpo, dict):
            raise ErroAnthropic("invalid_request_error", "request body must be a JSON object")
        _modelo_do_corpo(corpo)
        _conferir_modelo_servido(corpo, contexto["motor"], contexto.get("controlador_modelos"))
        mensagens, textos_sistema, adicoes = converter_mensagens(corpo.get("messages"),
                                                                 OrcamentoImagens(contexto["motor"], so_contagem=True))
        sistema = sistema_do_pedido(corpo, textos_sistema)
        campos = converter_ferramentas(corpo, adicoes)
        raciocinio = converter_raciocinio(corpo.get("thinking"), "escolha_ferramenta" in campos)
        total = int(contexto["motor"].contar_tokens(mensagens, sistema, campos.get("ferramentas"),
                                                    campos.get("escolha_ferramenta"),
                                                    raciocinio.get("variaveis_template")))
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)
    except PedidoInvalido as recusa:
        return resposta_erro("invalid_request_error", f"engine: {recusa}")
    except Exception as erro:
        return resposta_erro("api_error", f"engine: {type(erro).__name__}: {erro}")
    return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": {"input_tokens": total}}
