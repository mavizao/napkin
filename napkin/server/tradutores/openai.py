"""Tradutor da API OpenAI para o motor do servidor mk395.

Converte os pedidos HTTP no formato da API OpenAI (Chat Completions e Completions
legado) para o pedido interno do motor descrito em `CONTRATO.md` e converte os
eventos do motor de volta para as respostas e os chunks SSE da OpenAI.

Responsabilidades:
- `POST /v1/chat/completions`: valida o corpo, traduz `messages` (papéis
  `system`, `developer`, `user`, `assistant` e `tool`; conteúdo em string ou em
  lista de partes de texto e, nas mensagens `user` e `tool`, de imagem
  `image_url` com URL `data:` em base64, pré-processada em `motor/visao.py` e
  mantida na ordem das partes; URL http(s) é recusada com 400, porque o servidor
  não busca imagens pela rede, e vídeo também), valida `reasoning_effort` (vocabulário da OpenAI;
  `none` desliga o raciocínio), `enable_thinking` e `chat_template_kwargs` do
  checkpoint, e devolve `chat.completion` ou o fluxo de
  `chat.completion.chunk` terminado em `data: [DONE]`;
- `POST /v1/completions`: Completions legado, só com `prompt` de texto;
- `GET /v1/models`: lista os modelos Qwen reais (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) com indicação do modelo ativo;
- `GET /health`: estado resumido do motor;
- erros sempre no formato `{"error": {"message", "type", "param", "code"}}`.

Chamada de função (tool use):
- `tools` (cada item `{"type": "function", "function": {"name", "description",
  "parameters"}}`) vira `ferramentas` do pedido, na forma do chat template (o
  campo `strict` é aceito e ignorado);
- `tool_choice`: `auto` (ou ausente) passa as ferramentas; `none` não as passa
  ao template (mas `tools` continua validado, 400 se malformado); `required`
  vira escolha obrigatória e `{"type": "function", "function": {"name"}}` vira
  escolha específica (o motor força o começo da resposta com `<tool_call>` e
  desliga o raciocínio; por isso `enable_thinking` verdadeiro ou
  `reasoning_effort` diferente de `none` junto com escolha forçada são 400).
  Função nomeada fora de
  `tools` é 400;
- `parallel_tool_calls: false` vira `chamada_unica`: só a primeira chamada sai
  em `tool_calls`, as demais são descartadas e o descarte vai ao
  `diagnostico_ferramentas` do Registro; `finish_reason` continua `tool_calls`;
- histórico: `tool_calls` do assistente (com `function.arguments` em string
  JSON de objeto) viram `chamadas` estruturadas, e cada mensagem `tool` vira
  mensagem `tool` do motor com `id_chamada` = `tool_call_id`, conferida contra as
  chamadas pendentes (400 se não casar);
- resposta: eventos `chamada` do motor viram `message.tool_calls` (`id` =
  `call_` + ID do motor, `type: function`, `function.name`, `function.arguments`
  em string JSON), `finish_reason` é `tool_calls` e `content` é nulo quando não
  houve texto; em fluxo, cada chamada sai em `delta.tool_calls` com `index`,
  `id`, `type` e `function.name` (com `arguments` vazio) e depois os
  `function.arguments`. Os argumentos passam por `serializar_argumentos` (sem
  `NaN` nem `Infinity`); um não finito vira erro 500. O `content` (e a soma dos
  deltas em fluxo) é a junção dos trechos de texto: o texto gerado depois de
  chamadas, quando já houve texto antes, chega do motor começando com os
  espaços que o modelo gerou antes dele, então os trechos não ficam colados.

Raciocínio: por padrão no `MotorReal` (`variaveis_template={'enable_thinking': False}`),
o template fecha `<think></think>` vazio e o modelo responde direto sem gerar
`reasoning_content` (a menos que o pedido ligue `enable_thinking: true` ou
`reasoning_effort` diferente de `none`, ou o motor seja instanciado com raciocínio
ligado). Quando o prompt abre `<think>`, o motor separa o raciocínio do
modelo (o que vem antes de `</think>`) em eventos `raciocinio`, com ou sem
ferramentas, que saem em `message.reasoning_content` (ausente quando não houve
raciocínio) e, em fluxo, em `delta.reasoning_content`; nunca entram em
`content`. No Completions legado, saem em `choices[0].reasoning_content`, fora
de `text`.

Conexão viva em fluxo: os dois fluxos (chat e legado) passam por `nucleo.manter_vivo.intercalar_manter_vivo`, que
manda o comentário SSE padrão (`: keep-alive`) a cada silêncio de INTERVALO_MANTER_VIVO_S: a espera na fila, o
preparo da troca e o prefill (cerca de 27 minutos no perfil de 1.048.576 tokens do Qwen4) não deixam a conexão muda.
O comentário não é chunk: clientes da API OpenAI o descartam.

Recusa antes da geração: o pedido montado passa por `motor.conferir_pedido`
antes de abrir a resposta; a recusa (`PedidoInvalido`) sai como 400
`invalid_request_error` em JSON, também com `stream: true`, com o `code` de
`_CODIGO_RECUSA`. A recusa que o motor só pode dar depois do início
(`recusa_motor`) chega como bloco `{"error": ...}` do fluxo, sem `[DONE]`. Com a
fila reservada para uma troca de modelo ou de perfil, o pedido recebe 503
`model_switch_in_progress`.

Campos de amostragem (`temperature`, `top_p`, `top_k`, `seed`): validados aqui e repassados ao `MotorReal` na GPU
(Philox-4x32-10 + rejection sampling exato quando `temperature >= 1e-5`; `temperature = 0` ativa o caminho rápido
determinístico `δ = 0` com triagem 2-planos e cascata `DFlash2 T=8`). Campos aceitos e ignorados de propósito: `user`,
`stream_options` fora de fluxo, `model` (qualquer nome é
servido pelo modelo ativo, cujo id real volta em `model` da resposta; só o id
aposentado `mk395` é recusado com 404 `model_not_found` e a lista dos ids válidos, por
`catalogo_modelos.recusa_modelo_legado`). Campos desconhecidos também são
ignorados, como faz a API oficial com campos opcionais. As mensagens de erro
devolvidas ao cliente são em inglês (superfície pública NAPKIN), e as métricas
do motor saem na extensão `x_napkin` do último chunk de uso.

@package napkin.server.tradutores
@llmdoc Tradutor OpenAI: Chat Completions (com e sem fluxo), Completions legado,
    lista de modelos e saúde, sobre a interface `Motor.gerar` do contrato fixo.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator

from ..motor.base import MODELO_PADRAO, OrcamentoImagens, PedidoInvalido
from ..motor.ferramentas import ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_historico
from ..motor.visao import ErroImagem, ImagemPreparada, imagem_de_url_dados
from ..nucleo.catalogo_modelos import (ControladorTrocaModelo, id_modelo_ativo, motor_saudavel, recusa_modelo_legado,
                                       recusa_modelo_nao_servido)
from ..nucleo.chaves_api import CAMINHOS_MODELOS_OPENAI, chaves_em_ingles, valor_publico_en, valores_em_ingles
from ..nucleo.fila import ErroTrocaModeloEmAndamento
from ..nucleo.manter_vivo import intercalar_manter_vivo

MODELO = MODELO_PADRAO
"""Identificador padrão de fallback quando o motor não expõe nome próprio."""

TEMPERATURA_PADRAO = 0.7
"""Temperatura padrão da API OpenAI (`0.7`) aplicada quando `temperature` não vem no corpo (ou vem `null`); ativa a
amostragem estocástica real na GPU (com semente aleatória de 64 bits se `seed` for omitido). Para decodificação
determinística bit-exata (`δ = 0`, triagem 2-planos e `DFlash2 T=8` em `B=1`), envie `temperature: 0`."""

MAX_PARADAS = 4
"""Número máximo de sequências em `stop`, igual ao da API OpenAI."""

_MOTIVO_FIM = {"fim_turno": "stop", "parada": "stop", "max_tokens": "length", "chamada": "tool_calls"}
"""Tradução de `motivo` do evento `fim` do motor para `finish_reason` da OpenAI."""

_CODIGO_RECUSA = {"contexto_excedido": "context_length_exceeded", "saida_excedida": "invalid_value",
                  "recusa_motor": "engine_refused_request", "visao_ausente": "unsupported_content",
                  "imagem_excedida": "invalid_value"}
"""Tradução de `recusa` do evento `erro` com `pedido_invalido` para o `code` do erro 400 da OpenAI."""

PREFIXO_ID_CHAMADA = "call_"
"""Prefixo do `id` das `tool_calls` emitidas (o motor gera a parte hexadecimal)."""

_PAPEIS_ACEITOS = ("system", "developer", "user", "assistant", "tool")

ESFORCOS_OPENAI = {"none": None, "minimal": "low", "low": "low", "medium": "medium", "high": "xhigh",
                   "xhigh": "xhigh"}
"""`reasoning_effort` da API OpenAI → esforço do template (`xhigh`, `medium`, `low`); None = raciocínio desligado.

O template do checkpoint só conhece três esforços: `minimal` cai no mais curto e `high` no mais longo (o padrão do
template). `none` vira `enable_thinking` falso.
"""

CHAVES_KWARGS_TEMPLATE = ("enable_thinking", "reasoning_effort")
"""Chaves aceitas em `chat_template_kwargs` (convenção do vLLM e do SGLang), com os valores crus do template."""


class ErroOpenAI(Exception):
    """Erro de requisição que vira uma resposta no formato de erro da OpenAI.

    @llmdoc Exceção interna levantada durante a validação ou a geração; o
        manipulador da rota a converte em `{"error": {...}}` com o status dado.
    """

    def __init__(self, status: int, mensagem: str, tipo: str = "invalid_request_error",
                 codigo: str | None = None, parametro: str | None = None) -> None:
        """Guarda os dados do erro.

        @param status Status HTTP da resposta (400, 404, 500, 503 ...).
        @param mensagem Texto legível do erro, em inglês.
        @param tipo Valor do campo `type` (`invalid_request_error`, `server_error` ...).
        @param codigo Valor do campo `code`, ou None.
        @param parametro Nome do parâmetro culpado (campo `param`), ou None.
        @return None
        @llmdoc Construtor simples; não valida nada.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem
        self.tipo = tipo
        self.codigo = codigo
        self.parametro = parametro

    def corpo(self) -> dict:
        """Monta o corpo JSON do erro no formato da OpenAI.

        @return Dicionário `{"error": {"message", "type", "param", "code"}}`.
        @llmdoc Usado tanto na resposta JSON quanto no evento SSE de erro.
        """
        return {"error": {"message": self.mensagem, "type": self.tipo,
                          "param": self.parametro, "code": self.codigo}}


def _resposta_erro(erro: ErroOpenAI) -> dict:
    """Converte um `ErroOpenAI` em `Resposta` do núcleo.

    @param erro Erro a converter.
    @return `{"status", "cabecalhos", "json"}` com o corpo de erro.
    @llmdoc Ponto único de saída de erro das rotas JSON.
    """
    return {"status": erro.status, "cabecalhos": {}, "json": erro.corpo()}


def _bloco_sse(dados: Any) -> str:
    """Formata um bloco SSE `data:` completo, terminado em linha vazia.

    @param dados Objeto serializável em JSON ou a string literal `[DONE]`.
    @return Bloco SSE pronto para o núcleo escrever.
    @llmdoc Segue o formato da OpenAI: só linhas `data:`, sem `event:`.
    """
    texto = dados if isinstance(dados, str) else json.dumps(dados, ensure_ascii=False)
    return f"data: {texto}\n\n"


def _exigir_corpo(contexto: dict) -> dict:
    """Obtém o corpo JSON da requisição e exige que seja um objeto.

    @param contexto Contexto da rota (`corpo`, `motor` ...).
    @return O corpo como dicionário.
    @throws ErroOpenAI 400 quando o corpo falta ou não é um objeto JSON; 404 `model_not_found` com `param` nulo (a
        forma que a API oficial devolve para modelo inexistente) quando `model` é o id aposentado `mk395`, com os ids
        válidos na mensagem, ou quando o servidor é de modelo único e `model` é de outro modelo
        (`recusa_modelo_nao_servido`).
    @llmdoc Primeira validação de toda rota POST; as duas recusas valem para Chat Completions e Completions.
    """
    corpo = contexto.get("corpo")
    if not isinstance(corpo, dict):
        raise ErroOpenAI(400, "The request body must be a JSON object.", codigo="invalid_body")
    recusa = recusa_modelo_legado(corpo.get("model"))
    if recusa is None and contexto.get("motor") is not None:
        recusa = recusa_modelo_nao_servido(corpo.get("model"), contexto["motor"], contexto.get("controlador_modelos"))
    if recusa is not None:
        raise ErroOpenAI(404, recusa, codigo="model_not_found")
    return corpo


def _imagem_da_parte(parte: dict, caminho: str, orcamento: OrcamentoImagens) -> ImagemPreparada:
    """Decodifica e pré-processa a imagem de uma parte `image_url` com URL `data:` em base64.

    @param parte Parte `{"type": "image_url", "image_url": {"url", "detail"?}}` (ou com a URL em texto direto).
    @param caminho Caminho do parâmetro para a mensagem de erro.
    @param orcamento Orçamento de tokens de imagem do pedido, conferido antes de decodificar os pixels.
    @return ImagemPreparada pronta para o prompt.
    @throws ErroOpenAI 400 para URL ausente, URL http(s) (o servidor não busca imagens pela rede), outro esquema,
        imagem inválida (`ErroImagem`) ou recusa do motor pelo orçamento (`_erro_recusa`, os mesmos códigos da
        conferência no motor); 500 quando o servidor não tem o Pillow ou o numpy.
    @llmdoc `detail` é aceito e ignorado: a resolução é sempre a do processador oficial do checkpoint
        (`visao.imagem_de_url_dados`).
    """
    origem = parte.get("image_url")
    url = origem.get("url") if isinstance(origem, dict) else origem
    if not isinstance(url, str) or not url:
        raise ErroOpenAI(400, f"`{caminho}.image_url.url` is required.", codigo="invalid_value",
                         parametro=f"{caminho}.image_url.url")
    if url.lower().startswith(("http://", "https://")):
        raise ErroOpenAI(400, f"`{caminho}`: image URLs are not supported; the local engine does not fetch images "
                              "from the network, send the image as a base64 data URL (data:image/png;base64,...).",
                         codigo="unsupported_content", parametro=f"{caminho}.image_url.url")
    if not url.startswith("data:"):
        raise ErroOpenAI(400, f"`{caminho}`: the image URL must be a base64 data URL (data:image/png;base64,...).",
                         codigo="invalid_value", parametro=f"{caminho}.image_url.url")
    try:
        return imagem_de_url_dados(url, orcamento.reservar, formato=orcamento.formato_visao)
    except ErroImagem as erro:
        raise ErroOpenAI(400, f"`{caminho}`: {erro}.", codigo="invalid_image",
                         parametro=f"{caminho}.image_url.url") from erro
    except PedidoInvalido as recusa:
        raise _erro_recusa(recusa.evento()) from recusa
    except ImportError as erro:
        raise ErroOpenAI(500, f"Image support needs the Pillow and numpy packages on the server: {erro}",
                         tipo="server_error", codigo="engine_error") from erro


def _conteudo_das_partes(pedacos: list) -> str | list[dict]:
    """Monta o `conteudo` do contrato a partir dos textos e imagens de um `content`, na ordem.

    @param pedacos lista de textos (str) e imagens (`ImagemPreparada`).
    @return str | list[dict] sem imagens, a junção dos textos (o conteúdo de sempre); com imagens, a lista de partes
        `{"tipo": "texto", "texto"}` e `{"tipo": "imagem", "imagem"}`, com os textos seguidos unidos sem separador.
    @llmdoc Mesma junção dos textos de antes (sem separador), agora em volta das imagens.
    """
    if not any(isinstance(pedaco, ImagemPreparada) for pedaco in pedacos):
        return "".join(pedacos)
    saida = []
    for pedaco in pedacos:
        if isinstance(pedaco, ImagemPreparada):
            saida.append({"tipo": "imagem", "imagem": pedaco})
        elif saida and saida[-1]["tipo"] == "texto":
            saida[-1] = {"tipo": "texto", "texto": saida[-1]["texto"] + pedaco}
        else:
            saida.append({"tipo": "texto", "texto": pedaco})
    return saida


def _juntar_conteudos(anterior: str | list[dict], novo: str | list[dict], separador: str) -> str | list[dict]:
    """Une o conteúdo de duas mensagens seguidas do mesmo papel, com o separador entre elas.

    @param anterior conteúdo já acumulado (texto ou partes).
    @param novo conteúdo da mensagem seguinte (texto ou partes).
    @param separador texto entre os dois.
    @return str | list[dict] texto quando os dois são texto (a união de sempre); senão as partes dos dois com o
        separador numa parte de texto, os textos vizinhos unidos.
    @llmdoc Usado na união das mensagens `user` (e dos assistentes) seguidas.
    """
    if isinstance(anterior, str) and isinstance(novo, str):
        return anterior + separador + novo
    pedacos = []
    for conteudo in (anterior, separador, novo):
        if isinstance(conteudo, str):
            pedacos.append(conteudo)
        else:
            pedacos.extend(parte["texto"] if parte["tipo"] == "texto" else parte["imagem"] for parte in conteudo)
    return _conteudo_das_partes(pedacos)


def _texto_do_conteudo(conteudo: Any, parametro: str, aceitar_nulo: bool = False,
                       orcamento: OrcamentoImagens | None = None) -> str | list[dict]:
    """Extrai o conteúdo de um `content` da OpenAI (string ou lista de partes).

    @param conteudo Valor de `content`.
    @param parametro Caminho do parâmetro para a mensagem de erro (ex.: `messages[2].content`).
    @param aceitar_nulo Se True, `None` vale como texto vazio (assistente com `tool_calls`).
    @param orcamento Orçamento de tokens de imagem do pedido nas mensagens que aceitam imagem (`user` e `tool`): com
        ele, partes `image_url` com URL `data:` viram imagens; None nos papéis sem imagem, que a recusam.
    @return Texto concatenado das partes; com imagem, a lista de partes do contrato (`_conteudo_das_partes`).
    @throws ErroOpenAI 400 para imagem fora de `user` e `tool`, imagem por URL http(s), `input_image`/`image`, vídeo,
        áudio, arquivo ou formato inválido.
    @llmdoc Partes `text` e `refusal` viram texto; `image_url` com URL `data:` em base64 vira imagem, na ordem das
        partes, só onde o template aceita imagem.
    """
    if conteudo is None and aceitar_nulo:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a string or a list of content parts.",
                         codigo="invalid_type", parametro=parametro)
    pedacos = []
    for indice, parte in enumerate(conteudo):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(parte, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `type`.",
                             codigo="invalid_type", parametro=caminho)
        tipo = parte.get("type")
        if tipo == "text":
            texto = parte.get("text")
        elif tipo == "refusal":
            texto = parte.get("refusal")
        elif tipo == "image_url" and orcamento is not None:
            pedacos.append(_imagem_da_parte(parte, caminho, orcamento))
            continue
        elif tipo == "image_url":
            raise ErroOpenAI(400, f"`{caminho}`: images are only accepted in user and tool messages.",
                             codigo="unsupported_content", parametro=caminho)
        elif tipo in ("input_image", "image"):
            raise ErroOpenAI(400, f"`{caminho}`: `{tipo}` parts are not supported; send images as `image_url` parts "
                                  "with a base64 data URL.", codigo="unsupported_content", parametro=caminho)
        elif tipo in ("video_url", "video", "input_video"):
            raise ErroOpenAI(400, f"`{caminho}`: video is not supported; send images or text.",
                             codigo="unsupported_content", parametro=caminho)
        elif tipo in ("input_audio", "file", "input_file"):
            raise ErroOpenAI(400, f"`{caminho}`: `{tipo}` content is not supported; the local model only accepts "
                                  "text and images.", codigo="unsupported_content", parametro=caminho)
        else:
            raise ErroOpenAI(400, f"`{caminho}`: unknown part type `{tipo}`.",
                             codigo="invalid_value", parametro=caminho)
        if not isinstance(texto, str):
            raise ErroOpenAI(400, f"`{caminho}` must carry its text as a string.",
                             codigo="invalid_type", parametro=caminho)
        pedacos.append(texto)
    return _conteudo_das_partes(pedacos)


def _chamadas_estruturadas(chamadas: Any, parametro: str) -> list[dict]:
    """Converte `tool_calls` de uma mensagem do assistente nas `chamadas` do motor.

    @param chamadas Valor de `tool_calls`.
    @param parametro Caminho do parâmetro para a mensagem de erro.
    @return Lista `[{"id", "nome", "argumentos": dict}]`, na ordem recebida.
    @throws ErroOpenAI 400 quando `tool_calls` não é lista de objetos com `function`, ou quando
        `function.arguments` não é string JSON de um objeto.
    @llmdoc `arguments` vazio vale como objeto vazio. ID e nome são conferidos por
        `validar_historico` em `_traduzir_mensagens`.
    """
    if not isinstance(chamadas, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a list.", codigo="invalid_type", parametro=parametro)
    saida = []
    for indice, chamada in enumerate(chamadas):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(chamada, dict) or not isinstance(chamada.get("function"), dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `function`.",
                             codigo="invalid_type", parametro=caminho)
        funcao = chamada["function"]
        argumentos = funcao.get("arguments")
        try:
            argumentos = json.loads(argumentos) if argumentos else {}
        except (TypeError, json.JSONDecodeError):
            argumentos = None
        if not isinstance(argumentos, dict):
            raise ErroOpenAI(400, f"`{caminho}.function.arguments` must be a JSON string of an object.",
                             codigo="invalid_value", parametro=f"{caminho}.function.arguments")
        saida.append({"id": chamada.get("id"), "nome": funcao.get("name"), "argumentos": argumentos})
    return saida


def _traduzir_mensagens(mensagens: Any, orcamento: OrcamentoImagens) -> tuple[str, list[dict]]:
    """Traduz `messages` da OpenAI para `sistema` e `mensagens` do motor.

    @param mensagens Valor de `messages`.
    @param orcamento Orçamento de tokens de imagem do pedido (`OrcamentoImagens` do motor da rota): as imagens são
        lidas em ordem e a recusa sai antes de decodificar a que passaria do limite.
    @return Tupla `(sistema, mensagens)` no contrato do motor (assistente com `chamadas`, `tool` com `id_chamada`).
    @throws ErroOpenAI 400 para lista vazia, papel desconhecido, conteúdo inválido ou mensagem `tool` que não
        responde a uma chamada pendente.
    @llmdoc `system` e `developer` vão para `sistema` (unidos por linha em branco);
        mensagens `user` seguidas são unidas, e assistentes seguidos também (somando
        as chamadas), com as imagens no lugar (`_juntar_conteudos`); mensagens `tool`
        nunca são unidas, uma por resultado. Imagem só em `user` e `tool`.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise ErroOpenAI(400, "`messages` must be a non-empty list.", codigo="invalid_value", parametro="messages")
    sistema: list[str] = []
    saida: list[dict] = []
    for indice, mensagem in enumerate(mensagens):
        caminho = f"messages[{indice}]"
        if not isinstance(mensagem, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object.", codigo="invalid_type", parametro=caminho)
        papel = mensagem.get("role")
        if papel not in _PAPEIS_ACEITOS:
            raise ErroOpenAI(400, f"Invalid `{caminho}.role`: `{papel}`. Accepted: {', '.join(_PAPEIS_ACEITOS)}.",
                             codigo="invalid_value", parametro=f"{caminho}.role")
        if papel in ("system", "developer"):
            sistema.append(_texto_do_conteudo(mensagem.get("content"), f"{caminho}.content"))
            continue
        convertida = {"papel": papel}
        if papel == "assistant":
            convertida["conteudo"] = _texto_do_conteudo(mensagem.get("content"), f"{caminho}.content", aceitar_nulo=True)
            if mensagem.get("tool_calls"):
                convertida["chamadas"] = _chamadas_estruturadas(mensagem["tool_calls"], f"{caminho}.tool_calls")
        elif papel == "tool":
            convertida["conteudo"] = _texto_do_conteudo(mensagem.get("content"), f"{caminho}.content",
                                                        orcamento=orcamento)
            convertida["id_chamada"] = mensagem.get("tool_call_id")
        else:
            convertida["conteudo"] = _texto_do_conteudo(mensagem.get("content"), f"{caminho}.content",
                                                        orcamento=orcamento)
        anterior = saida[-1] if saida else None
        if anterior is not None and papel != "tool" and anterior["papel"] == papel:
            anterior["conteudo"] = _juntar_conteudos(anterior["conteudo"], convertida["conteudo"], "\n\n")
            if convertida.get("chamadas"):
                anterior["chamadas"] = anterior.get("chamadas", []) + convertida["chamadas"]
        else:
            saida.append(convertida)
    if not saida:
        raise ErroOpenAI(400, "`messages` needs at least one `user`, `assistant` or `tool` message.",
                         codigo="invalid_value", parametro="messages")
    try:
        validar_historico(saida)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`messages`: {erro}", codigo="invalid_value", parametro="messages") from erro
    return "\n\n".join(sistema), saida


def _ler_inteiro_positivo(corpo: dict, nome: str) -> int | None:
    """Lê um parâmetro inteiro positivo opcional.

    @param corpo Corpo da requisição.
    @param nome Nome do parâmetro.
    @return O valor, ou None quando ausente ou nulo.
    @throws ErroOpenAI 400 quando o valor não é inteiro maior que zero.
    @llmdoc Usado para `max_tokens`, `max_completion_tokens` e `n`.
    """
    valor = corpo.get(nome)
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        raise ErroOpenAI(400, f"`{nome}` must be an integer greater than zero.", codigo="invalid_value", parametro=nome)
    return valor


def _parametros_comuns(corpo: dict) -> dict:
    """Valida e traduz os parâmetros comuns a Chat Completions e Completions.

    @param corpo Corpo da requisição.
    @return Dicionário com `max_tokens` (None quando o cliente não manda nenhum dos dois campos), `temperatura`,
        `top_p`, `top_k`, `seed`, `parar`, `fluxo`, `incluir_uso`, `thinking_budget` e `anti_loop`.
    @throws ErroOpenAI 400 para valores fora do aceito (`n` diferente de 1, `stop` inválido, `top_p`/`top_k`/`seed` ...).
    @llmdoc `max_completion_tokens` tem prioridade sobre `max_tokens`; `user` é aceito e ignorado; `temperature`,
        `top_p`, `top_k` (`0..2^32-1`) e `seed` são validados e repassados ao motor nativo na GPU. Sem limite do
        cliente, quem decide é o motor (`orcamento_saida`: até `MAX_TOKENS_PADRAO`, limitado ao que o prompt deixa
        livre no contexto), como a API OpenAI, que sem `max_tokens` gera até o fim do contexto.
    """
    n = _ler_inteiro_positivo(corpo, "n")
    if n is not None and n != 1:
        raise ErroOpenAI(400, "`n` must be 1: the server generates a single choice per request.",
                         codigo="invalid_value", parametro="n")
    max_tokens = _ler_inteiro_positivo(corpo, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = _ler_inteiro_positivo(corpo, "max_tokens")

    thinking_budget = _ler_inteiro_positivo(corpo, "thinking_budget")
    anti_loop = corpo.get("anti_loop")
    if anti_loop is not None and not isinstance(anti_loop, bool):
        raise ErroOpenAI(400, "`anti_loop` must be a boolean.", codigo="invalid_type", parametro="anti_loop")

    temperatura = corpo.get("temperature")
    if temperatura is None:
        temperatura = TEMPERATURA_PADRAO
    if isinstance(temperatura, bool) or not isinstance(temperatura, (int, float)) or not 0 <= temperatura <= 2:
        raise ErroOpenAI(400, "`temperature` must be a number between 0 and 2.", codigo="invalid_value", parametro="temperature")

    top_p = corpo.get("top_p")
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
            raise ErroOpenAI(400, "`top_p` must be a number in (0, 1].", codigo="invalid_value", parametro="top_p")
        top_p = float(top_p)

    top_k = corpo.get("top_k")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 0xFFFFFFFF):
            raise ErroOpenAI(400, "`top_k` must be an integer between 0 and 4294967295.",
                             codigo="invalid_value", parametro="top_k")

    seed = corpo.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ErroOpenAI(400, "`seed` must be an integer.", codigo="invalid_type", parametro="seed")

    parar = corpo.get("stop")
    if parar is None:
        parar = []
    elif isinstance(parar, str):
        parar = [parar]
    if not isinstance(parar, list) or not all(isinstance(item, str) and item for item in parar):
        raise ErroOpenAI(400, "`stop` must be a string or a list of non-empty strings.",
                         codigo="invalid_value", parametro="stop")
    if len(parar) > MAX_PARADAS:
        raise ErroOpenAI(400, f"`stop` accepts at most {MAX_PARADAS} sequences.", codigo="invalid_value", parametro="stop")

    fluxo = corpo.get("stream")
    if fluxo is None:
        fluxo = False
    if not isinstance(fluxo, bool):
        raise ErroOpenAI(400, "`stream` must be a boolean.", codigo="invalid_type", parametro="stream")
    opcoes = corpo.get("stream_options")
    if opcoes is None:
        opcoes = {}
    if not isinstance(opcoes, dict):
        raise ErroOpenAI(400, "`stream_options` must be an object.", codigo="invalid_type", parametro="stream_options")
    incluir_uso = opcoes.get("include_usage", False)
    if not isinstance(incluir_uso, bool):
        raise ErroOpenAI(400, "`stream_options.include_usage` must be a boolean.",
                         codigo="invalid_type", parametro="stream_options.include_usage")

    return {"max_tokens": max_tokens, "temperatura": float(temperatura), "top_p": top_p, "top_k": top_k,
            "seed": seed, "parar": parar, "fluxo": fluxo, "incluir_uso": incluir_uso,
            "thinking_budget": thinking_budget, "anti_loop": anti_loop}


def _traduzir_ferramentas(corpo: dict) -> dict:
    """Traduz `tools`, `tool_choice` e `parallel_tool_calls` nos campos `ferramentas`,
    `escolha_ferramenta` e `chamada_unica` do pedido.

    @param corpo Corpo da requisição.
    @return Campos a acrescentar ao pedido (vazio sem ferramentas ou com `tool_choice` `none`).
    @throws ErroOpenAI 400 para `tools` malformado, `tool_choice` inválido, escolha forçada sem
        ferramentas, função nomeada fora de `tools` ou `parallel_tool_calls` que não é booleano.
    @llmdoc Lista `tools` vazia equivale a não mandar ferramentas. `tools` é validado sempre,
        inclusive com `none`, pela mesma `preparar_ferramentas` do motor, para o erro sair como
        400 antes do motor; só depois o `none` descarta as ferramentas. `parallel_tool_calls`
        falso vira `chamada_unica`.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise ErroOpenAI(400, "`tools` must be a list.", codigo="invalid_type", parametro="tools")
    lista = []
    for indice, ferramenta in enumerate(ferramentas or []):
        if (not isinstance(ferramenta, dict) or ferramenta.get("type") != "function"
                or not isinstance(ferramenta.get("function"), dict)):
            caminho = f"tools[{indice}]"
            raise ErroOpenAI(400, f"`{caminho}` must be `{{\"type\": \"function\", \"function\": {{\"name\": ...}}}}`.",
                             codigo="invalid_value", parametro=caminho)
        funcao = ferramenta["function"]
        lista.append(ferramenta_template(funcao.get("name"), funcao.get("description"), funcao.get("parameters")))
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None or escolha_bruta in ("auto", "none"):
        escolha = None
    elif escolha_bruta == "required":
        escolha = {"tipo": "obrigatoria"}
    elif (isinstance(escolha_bruta, dict) and escolha_bruta.get("type") == "function"
          and isinstance(escolha_bruta.get("function"), dict)):
        escolha = {"tipo": "especifica", "nome": escolha_bruta["function"].get("name")}
    else:
        raise ErroOpenAI(400, "`tool_choice` accepts `none`, `auto`, `required` or "
                         "`{\"type\": \"function\", \"function\": {\"name\": ...}}`.",
                         codigo="invalid_value", parametro="tool_choice")
    paralelas = corpo.get("parallel_tool_calls")
    if paralelas is not None and not isinstance(paralelas, bool):
        raise ErroOpenAI(400, "`parallel_tool_calls` must be a boolean.", codigo="invalid_type",
                         parametro="parallel_tool_calls")
    campos = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`tools`: {erro}", codigo="invalid_value", parametro="tools") from erro
    if escolha_bruta == "none":
        return {}
    if lista and paralelas is False:
        campos["chamada_unica"] = True
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
        try:
            preparar_ferramentas(campos)
        except ValueError as erro:
            raise ErroOpenAI(400, f"`tool_choice`: {erro}", codigo="invalid_value", parametro="tool_choice") from erro
    return campos


def _novo_id(prefixo: str) -> str:
    """Gera um identificador de resposta no estilo da OpenAI.

    @param prefixo Prefixo (`chatcmpl` ou `cmpl`).
    @return Identificador `prefixo-<hex>`.
    @llmdoc O mesmo identificador vai para o pedido do motor e para a resposta.
    """
    return f"{prefixo}-{uuid.uuid4().hex}"


def _uso(tokens_prompt: int, tokens_saida: int, reaproveitados: int) -> dict:
    """Monta o objeto `usage` da OpenAI.

    @param tokens_prompt Tokens do prompt informados no evento `inicio`.
    @param tokens_saida Tokens gerados informados no evento `fim`.
    @param reaproveitados Tokens do prompt servidos pelo cache do motor.
    @return `{"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details": {"cached_tokens"}}`.
    @llmdoc Igual nas respostas com e sem fluxo.
    """
    return {"prompt_tokens": tokens_prompt, "completion_tokens": tokens_saida,
            "total_tokens": tokens_prompt + tokens_saida,
            "prompt_tokens_details": {"cached_tokens": reaproveitados}}


def _erro_recusa(evento: dict) -> ErroOpenAI:
    """Erro OpenAI de um evento `erro` com `pedido_invalido`.

    @param evento Evento `erro` do contrato, com `recusa` e `mensagem`.
    @return ErroOpenAI 400 `invalid_request_error` com o `code` de `_CODIGO_RECUSA`, ou 500 `engine_error` para
        motivo de recusa desconhecido.
    @llmdoc Ponto único da tradução da recusa: vale para a conferência prévia (`_conferir_no_motor`) e para o evento
        que chega durante a geração (`recusa_motor`, depois do `inicio`).
    """
    codigo = _CODIGO_RECUSA.get(evento.get("recusa"))
    if codigo is None:
        return ErroOpenAI(500, f"The engine refused the request with an unknown reason "
                               f"`{evento.get('recusa')}`: {evento.get('mensagem', 'no message')}",
                          tipo="server_error", codigo="engine_error")
    return ErroOpenAI(400, f"Request refused by the engine: {evento.get('mensagem', 'no message')}", codigo=codigo)


def _conferir_no_motor(motor: Any, pedido: dict) -> None:
    """Confere o pedido no motor antes de abrir a resposta.

    @param motor Motor do contrato (`conferir_pedido`).
    @param pedido Pedido já montado.
    @return None quando o pedido cabe no motor.
    @throws ErroOpenAI 400 (`_erro_recusa`) para `PedidoInvalido`; 503 `model_switch_in_progress` com a fila
        reservada para troca de modelo ou de perfil; 500 `engine_error` para outra falha da conferência.
    @llmdoc Chamada pelas duas rotas de geração, com e sem fluxo, antes do 200: é o que faz a recusa por contexto sair
        como 400 JSON também com `stream: true`.
    """
    try:
        motor.conferir_pedido(pedido)
    except PedidoInvalido as recusa:
        raise _erro_recusa(recusa.evento()) from recusa
    except ErroTrocaModeloEmAndamento as troca:
        raise ErroOpenAI(503, str(troca), tipo="server_error", codigo="model_switch_in_progress") from troca
    except Exception as excecao:
        raise ErroOpenAI(500, f"Engine failure: {excecao}", tipo="server_error", codigo="engine_error") from excecao


class _Geracao:
    """Consome os eventos do motor e acumula o que a resposta precisa.

    @llmdoc Envolve `Motor.gerar`: entrega os deltas de raciocínio e de texto e as chamadas conforme chegam e
        guarda tokens do prompt, tokens reaproveitados, tokens de saída e `finish_reason`.
    """

    def __init__(self, motor: Any, pedido: dict) -> None:
        """Prepara a geração sem chamar o motor ainda.

        @param motor Instância com `gerar(pedido)`.
        @param pedido Pedido no formato do motor.
        @return None
        @llmdoc A chamada ao motor só acontece em `eventos()`, para o fluxo começar preguiçoso.
        """
        self.motor = motor
        self.pedido = pedido
        self.tokens_prompt = 0
        self.reaproveitados = 0
        self.tokens_saida = 0
        self.metricas = {}
        self.motivo: str | None = None
        self.inicio_mono = 0.0
        self.primeiro_delta_mono: float | None = None
        self.fim_mono = 0.0

    def timings(self) -> dict:
        """Bloco `timings` compatível com llama.cpp / OpenAI extras com métricas medidas da requisição.

        @return dict `prompt_n`, `cache_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
                `predicted_per_second` e `ttft_ms`.
        @llmdoc Lê diretamente as chaves oficiais de `CHAVES_METRICAS` (`ttft_ms`, `prefill_tok_s`, `decode_tok_s`,
                `duracao_ms`) publicadas pelo motor, evitando contaminar `predicted_ms` com fila ou preparo da troca.
        """
        m = self.metricas
        prompt_calc = max(0, self.tokens_prompt - self.reaproveitados)
        ttft_ms = m.get("ttft_ms")
        if ttft_ms is None and self.primeiro_delta_mono is not None and self.inicio_mono > 0:
            ttft_ms = (self.primeiro_delta_mono - self.inicio_mono) * 1000.0
        prompt_ms = ttft_ms if ttft_ms is not None else 0.0
        prefill_tps = m.get("prefill_tok_s")
        if prefill_tps is None and prompt_calc > 0 and prompt_ms > 0:
            prefill_tps = prompt_calc / (prompt_ms / 1000.0)
        decode_tps = m.get("decode_tok_s")
        if decode_tps is not None and decode_tps > 0 and self.tokens_saida > 0:
            pred_ms = (self.tokens_saida / float(decode_tps)) * 1000.0
        else:
            duracao_ms = m.get("duracao_ms")
            if duracao_ms is None and self.fim_mono > self.inicio_mono > 0:
                duracao_ms = (self.fim_mono - self.inicio_mono) * 1000.0
            pred_ms = max(0.0, float(duracao_ms) - float(prompt_ms)) if duracao_ms is not None else 0.0
            if decode_tps is None and self.tokens_saida > 0 and pred_ms > 0:
                decode_tps = self.tokens_saida / (pred_ms / 1000.0)
        return {
            "prompt_n": prompt_calc,
            "cache_n": self.reaproveitados,
            "prompt_ms": round(float(prompt_ms), 2),
            "predicted_n": self.tokens_saida,
            "predicted_ms": round(float(pred_ms), 2),
            "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
            "prompt_per_second": round(float(prefill_tps), 2) if prefill_tps is not None else None,
            "predicted_per_second": round(float(decode_tps), 2) if decode_tps is not None else None,
        }

    def eventos(self) -> Iterator[dict]:
        """Itera os eventos `raciocinio`, `texto` e `chamada` da geração.

        @return Iterador dos eventos `raciocinio` e `texto` (`delta`) e `chamada` (`id`, `nome`, `argumentos`) do
            motor, na ordem em que chegam.
        @throws ErroOpenAI 400 para evento `erro` com `pedido_invalido` (recusa limpa da primeira linha da troca, que
            chega depois do `inicio`), pela tradução de `_erro_recusa`; 500 para os demais eventos `erro`, exceção do
            motor, motivo de fim desconhecido ou fluxo encerrado sem evento `fim`.
        @llmdoc Eventos `fase` são ignorados; ao terminar, `motivo` guarda o `finish_reason`.
        """
        try:
            self.inicio_mono = time.monotonic()
            eventos = self.motor.gerar(self.pedido)
            for evento in eventos:
                tipo = evento.get("tipo")
                if tipo == "inicio":
                    self.tokens_prompt = int(evento.get("tokens_prompt", 0))
                    self.reaproveitados = int(evento.get("tokens_reaproveitados", 0))
                elif tipo in ("raciocinio", "texto", "chamada"):
                    if self.primeiro_delta_mono is None:
                        self.primeiro_delta_mono = time.monotonic()
                    yield evento
                elif tipo == "fim":
                    self.fim_mono = time.monotonic()
                    motivo = evento.get("motivo")
                    if motivo not in _MOTIVO_FIM:
                        raise ErroOpenAI(500, f"The engine finished with an unknown reason `{motivo}`.",
                                         tipo="server_error", codigo="engine_error")
                    self.motivo = _MOTIVO_FIM[motivo]
                    self.tokens_saida = int(evento.get("tokens_saida", 0))
                    self.metricas = dict(evento.get("metricas") or {})
                    if evento.get("motor_real"):
                        detalhe = evento["motor_real"]
                        self.metricas.update({nome: detalhe[nome] for nome in ("preparo_ms", "ttft_com_preparo_ms")
                                              if nome in detalhe})
                    return
                elif tipo == "erro" and evento.get("pedido_invalido") is True:
                    raise _erro_recusa(evento)
                elif tipo == "erro" and evento.get("troca_modelo") is True:
                    raise ErroOpenAI(503, evento.get("mensagem", "A model switch is in progress."),
                                     tipo="server_error", codigo="model_switch_in_progress")
                elif tipo == "erro":
                    raise ErroOpenAI(500, f"Engine error: {evento.get('mensagem', 'no message')}",
                                     tipo="server_error", codigo="engine_error")
        except ErroOpenAI:
            raise
        except Exception as excecao:
            raise ErroOpenAI(500, f"Engine failure: {excecao}", tipo="server_error", codigo="engine_error") from excecao
        raise ErroOpenAI(500, "The engine ended the generation without the end event.", tipo="server_error",
                         codigo="engine_error")


def _opcoes_raciocinio(corpo: dict) -> dict:
    """Extrai as preferências do template para Chat Completions.

    @param corpo Corpo da requisição.
    @return Preferências explícitas, ou dicionário vazio para preservar o padrão do servidor.
    @throws ErroOpenAI 400 para tipo incorreto, esforço não suportado, chave desconhecida em `chat_template_kwargs`,
            valores divergentes entre o corpo e `chat_template_kwargs`, ou esforço junto a raciocínio desligado.
    @llmdoc Duas fontes: o corpo (`enable_thinking` e `reasoning_effort` no vocabulário da OpenAI, de
            `ESFORCOS_OPENAI`, em que `none` desliga o raciocínio) e `chat_template_kwargs` (valores crus do template,
            `ESFORCOS_RACIOCINIO`). A mesma chave nas duas fontes precisa concordar. O template não aplica esforço
            quando `enable_thinking` é falso, por isso essa combinação é recusada. Pedidos com os valores antigos
            (`xhigh`, `medium`, `low`, `enable_thinking`) dão as mesmas preferências de antes. `chat_template_kwargs`
            nulo vale ausente (clientes que serializam o campo opcional como null), como o `thinking` nulo da API
            Anthropic; chave desconhecida dentro dele continua 400.
    """
    fontes = [("", corpo, ESFORCOS_OPENAI)]
    if corpo.get("chat_template_kwargs") is not None:
        from napkin.server.serve_395 import ESFORCOS_RACIOCINIO

        kwargs = corpo["chat_template_kwargs"]
        if not isinstance(kwargs, dict):
            raise ErroOpenAI(400, "`chat_template_kwargs` must be an object.", codigo="invalid_type",
                             parametro="chat_template_kwargs")
        desconhecidas = sorted(set(kwargs) - set(CHAVES_KWARGS_TEMPLATE))
        if desconhecidas:
            raise ErroOpenAI(400, "`chat_template_kwargs` only accepts " + ", ".join(CHAVES_KWARGS_TEMPLATE) + ".",
                             codigo="invalid_value", parametro="chat_template_kwargs." + desconhecidas[0])
        fontes.append(("chat_template_kwargs.", kwargs, {esforco: esforco for esforco in ESFORCOS_RACIOCINIO}))
    opcoes = {}
    for prefixo, fonte, esforcos in fontes:
        parcial = {}
        if "enable_thinking" in fonte:
            ativado = fonte["enable_thinking"]
            if not isinstance(ativado, bool):
                raise ErroOpenAI(400, f"`{prefixo}enable_thinking` must be a boolean.", codigo="invalid_type",
                                 parametro=prefixo + "enable_thinking")
            parcial["enable_thinking"] = ativado
        if "reasoning_effort" in fonte:
            esforco = fonte["reasoning_effort"]
            if not isinstance(esforco, str) or esforco not in esforcos:
                raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` accepts " + ", ".join(esforcos) + ".",
                                 codigo="invalid_value", parametro=prefixo + "reasoning_effort")
            if esforcos[esforco] is None:
                if parcial.get("enable_thinking") is True:
                    raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` `none` contradicts `enable_thinking` true.",
                                     codigo="invalid_value", parametro=prefixo + "reasoning_effort")
                parcial["enable_thinking"] = False
            else:
                parcial["reasoning_effort"] = esforcos[esforco]
        for chave, valor in parcial.items():
            if opcoes.get(chave, valor) != valor:
                raise ErroOpenAI(400, f"`{prefixo}{chave}` differs from the value given in the body.",
                                 codigo="invalid_value", parametro=prefixo + chave)
            opcoes[chave] = valor
    if opcoes.get("enable_thinking") is False and "reasoning_effort" in opcoes:
        raise ErroOpenAI(400, "`reasoning_effort` does not apply when `enable_thinking` is false.",
                         codigo="invalid_value", parametro="reasoning_effort")
    return opcoes


def _montar_pedido(identificador: str, sistema: str, mensagens: list[dict], parametros: dict,
                   variaveis_template: dict | None = None, ferramentas: dict | None = None,
                   modelo_ativo: str = MODELO) -> dict:
    """Monta o pedido no formato do motor.

    @param identificador Identificador da requisição.
    @param sistema Texto de sistema (pode ser vazio).
    @param mensagens Mensagens já traduzidas.
    @param parametros Saída de `_parametros_comuns`.
    @param variaveis_template Override opcional e local ao pedido de chat.
    @param ferramentas Saída de `_traduzir_ferramentas` (campos `ferramentas` e `escolha_ferramenta`), ou None.
    @param modelo_ativo Identificador real do modelo ativo (ex.: `Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @return Pedido do contrato do motor, com `max_tokens`, preferências do template e ferramentas só quando
        explicitados.
    @llmdoc Ponto único de construção do pedido para as duas rotas de geração.
    """
    pedido = {"id": identificador, "sistema": sistema, "mensagens": mensagens,
              "temperatura": parametros["temperatura"], "parar": parametros["parar"], "modelo": modelo_ativo}
    if parametros.get("top_p") is not None:
        pedido["top_p"] = parametros["top_p"]
    if parametros.get("top_k") is not None:
        pedido["top_k"] = parametros["top_k"]
    if parametros.get("seed") is not None:
        pedido["seed"] = parametros["seed"]
    if parametros["max_tokens"] is not None:
        pedido["max_tokens"] = parametros["max_tokens"]
    if parametros.get("thinking_budget") is not None:
        pedido["thinking_budget"] = parametros["thinking_budget"]
    if parametros.get("anti_loop") is not None:
        pedido["anti_loop"] = parametros["anti_loop"]
    if variaveis_template:
        pedido["variaveis_template"] = variaveis_template
    if ferramentas:
        pedido.update(ferramentas)
    return pedido


def _argumentos_ou_erro(evento: dict) -> str:
    """Serializa os argumentos de um evento `chamada` para `function.arguments`.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @return String JSON dos argumentos.
    @throws ErroOpenAI 500 quando os argumentos têm número não finito (`NaN`, `Infinity`), que não é JSON válido.
    @llmdoc Ponto único da serialização nas respostas com e sem fluxo.
    """
    try:
        return serializar_argumentos(evento["argumentos"])
    except ValueError as erro:
        raise ErroOpenAI(500, f"The arguments of the `{evento['nome']}` call are not valid JSON: {erro}",
                         tipo="server_error", codigo="engine_error") from erro


def _chamada_openai(evento: dict) -> dict:
    """Converte um evento `chamada` do motor numa `tool_call` da OpenAI.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @return `{"id": "call_...", "type": "function", "function": {"name", "arguments": str JSON}}`.
    @throws ErroOpenAI 500 os de `_argumentos_ou_erro`.
    @llmdoc Usado na resposta sem fluxo; o fluxo manda os mesmos campos em dois chunks.
    """
    return {"id": PREFIXO_ID_CHAMADA + evento["id"], "type": "function",
            "function": {"name": evento["nome"], "arguments": _argumentos_ou_erro(evento)}}


def _fluxo_chat(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool,
                modelo_resposta: str = MODELO) -> Iterator[str]:
    """Gera os blocos SSE de `chat.completion.chunk`.

    @param geracao Geração preparada.
    @param identificador Identificador da resposta.
    @param criado Instante de criação (segundos Unix).
    @param incluir_uso Se True, emite o chunk final de `usage` e `usage: null` nos demais.
    @param modelo_resposta ID real do modelo ativo ecoado em `model`.
    @return Iterador de blocos SSE, terminando em `data: [DONE]`.
    @llmdoc Ordem: `delta.role`, deltas de `reasoning_content` (eventos `raciocinio`), de
        `content` e de `tool_calls` na ordem da resposta,
        `finish_reason`, `usage` (se pedido) e `[DONE]`. Cada chamada sai em dois chunks: o
        primeiro com `index`, `id`, `type` e `function.name` (e `arguments` vazio), o segundo
        com `function.arguments`. Erro no meio do fluxo (inclusive argumentos com número não
        finito, conferidos antes do primeiro chunk da chamada) vira um bloco `{"error": ...}` e
        encerra sem `[DONE]`.
    """
    def chunk(delta: dict, motivo: str | None) -> dict:
        """Monta um `chat.completion.chunk` com um único `choices[0]`.

        @param delta Conteúdo de `choices[0].delta`.
        @param motivo `finish_reason`, ou None antes do fim.
        @return Corpo do chunk (com `usage: null` quando o uso foi pedido).
        @llmdoc Função interna do fluxo.
        """
        corpo = {"id": identificador, "object": "chat.completion.chunk", "created": criado, "model": modelo_resposta,
                 "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": motivo}]}
        if incluir_uso:
            corpo["usage"] = None
        return corpo

    yield _bloco_sse(chunk({"role": "assistant", "content": ""}, None))
    try:
        indice_chamada = 0
        for evento in geracao.eventos():
            if evento["tipo"] == "chamada":
                argumentos_json = _argumentos_ou_erro(evento)
                yield _bloco_sse(chunk({"tool_calls": [{
                    "index": indice_chamada, "id": PREFIXO_ID_CHAMADA + evento["id"], "type": "function",
                    "function": {"name": evento["nome"], "arguments": ""}}]}, None))
                yield _bloco_sse(chunk({"tool_calls": [{
                    "index": indice_chamada, "function": {"arguments": argumentos_json}}]}, None))
                indice_chamada += 1
            elif evento.get("delta"):
                campo = "reasoning_content" if evento["tipo"] == "raciocinio" else "content"
                yield _bloco_sse(chunk({campo: evento["delta"]}, None))
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield _bloco_sse(chunk({}, geracao.motivo))
    if incluir_uso:
        fim = {"id": identificador, "object": "chat.completion.chunk", "created": criado, "model": modelo_resposta,
               "choices": [], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados),
               "timings": geracao.timings()}
        if geracao.metricas:
            # Extensão própria com as chaves públicas em inglês (`x_napkin.metrics`), as mesmas de `chaves_api`.
            fim["x_napkin"] = chaves_em_ingles({"metricas": geracao.metricas})
        yield _bloco_sse(fim)
    yield _bloco_sse("[DONE]")


def chat_completions(contexto: dict) -> dict:
    """Manipulador de `POST /v1/chat/completions`.

    @param contexto Contexto da rota (`corpo`, `motor` ...).
    @return `Resposta` JSON (`chat.completion` ou erro) ou SSE (`chat.completion.chunk`).
    @llmdoc Valida tudo e confere o pedido no motor (`_conferir_no_motor`) antes de gerar,
        para que erro de parâmetro e recusa por contexto sempre saiam como 400 JSON, mesmo com
        `stream: true`. Escolha de ferramenta forçada desliga o raciocínio no motor, por isso é
        recusada junto com `enable_thinking` verdadeiro ou com esforço (`reasoning_effort` `none`
        vira `enable_thinking` falso e é aceito). Eventos
        `raciocinio` vão para `reasoning_content` (ausente quando não houve raciocínio) e nunca
        entram em `content`. Em fluxo, o SSE sai por `intercalar_manter_vivo` (comentário a cada
        silêncio de INTERVALO_MANTER_VIVO_S).
    """
    try:
        corpo = _exigir_corpo(contexto)
        sistema, mensagens = _traduzir_mensagens(corpo.get("messages"), OrcamentoImagens(contexto["motor"]))
        parametros = _parametros_comuns(corpo)
        variaveis_template = _opcoes_raciocinio(corpo)
        ferramentas = _traduzir_ferramentas(corpo)
        if "escolha_ferramenta" in ferramentas and (variaveis_template.get("enable_thinking") is True
                                                    or "reasoning_effort" in variaveis_template):
            raise ErroOpenAI(400, "A forced `tool_choice` (`required` or a named function) turns thinking off; "
                             "do not combine it with `enable_thinking: true` or with an effort that turns thinking "
                             "on: use `reasoning_effort: \"none\"` or omit the field.",
                             codigo="invalid_value", parametro="tool_choice")
        identificador = _novo_id("chatcmpl")
        modelo_ativo = id_modelo_ativo(contexto.get("motor"))
        pedido = _montar_pedido(identificador, sistema, mensagens, parametros, variaveis_template, ferramentas,
                                modelo_ativo=modelo_ativo)
        _conferir_no_motor(contexto["motor"], pedido)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    geracao = _Geracao(contexto["motor"], pedido)
    if parametros["fluxo"]:
        return {"status": 200, "cabecalhos": {},
                "sse": intercalar_manter_vivo(_fluxo_chat(geracao, identificador, criado, parametros["incluir_uso"],
                                                          modelo_ativo))}
    try:
        eventos = list(geracao.eventos())
        chamadas = [_chamada_openai(evento) for evento in eventos if evento["tipo"] == "chamada"]
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    texto = _juntar(eventos, "texto")
    mensagem = {"role": "assistant", "content": None if chamadas and not texto else texto, "refusal": None}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        mensagem["reasoning_content"] = raciocinio
    if chamadas:
        mensagem["tool_calls"] = chamadas
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "chat.completion", "created": criado, "model": modelo_ativo,
        "choices": [{"index": 0, "message": mensagem, "logprobs": None, "finish_reason": geracao.motivo}],
        "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados),
        "timings": geracao.timings()}}


def _juntar(eventos: list[dict], tipo: str) -> str:
    """Junta os deltas de um tipo de evento.

    @param eventos Eventos devolvidos por `_Geracao.eventos()`.
    @param tipo `texto` ou `raciocinio`.
    @return Concatenação dos `delta` desse tipo, na ordem.
    @llmdoc Usado pelas respostas sem fluxo de chat e do Completions legado.
    """
    return "".join(evento["delta"] for evento in eventos if evento["tipo"] == tipo)


def _prompt_legado(corpo: dict) -> str:
    """Extrai o `prompt` de texto do Completions legado.

    @param corpo Corpo da requisição.
    @return O texto do prompt.
    @throws ErroOpenAI 400 para prompt ausente, lista com mais de um texto, tokens ou
        opções não suportadas (`echo`, `suffix`, `logprobs`, `best_of` > 1).
    @llmdoc Aceita string ou lista com exatamente uma string.
    """
    prompt = corpo.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise ErroOpenAI(400, "`prompt` must be a string (or a list with a single string); tokens are not accepted.",
                         codigo="invalid_value", parametro="prompt")
    if corpo.get("echo"):
        raise ErroOpenAI(400, "`echo` is not supported.", codigo="unsupported_value", parametro="echo")
    if corpo.get("suffix"):
        raise ErroOpenAI(400, "`suffix` is not supported.", codigo="unsupported_value", parametro="suffix")
    if corpo.get("logprobs") is not None:
        raise ErroOpenAI(400, "`logprobs` is not supported.", codigo="unsupported_value", parametro="logprobs")
    melhor_de = corpo.get("best_of")
    if melhor_de is not None and melhor_de != 1:
        raise ErroOpenAI(400, "`best_of` must be 1.", codigo="unsupported_value", parametro="best_of")
    return prompt


def _fluxo_legado(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool,
                  modelo_resposta: str = MODELO) -> Iterator[str]:
    """Gera os blocos SSE do Completions legado (`text_completion`).

    @param geracao Geração preparada.
    @param identificador Identificador da resposta.
    @param criado Instante de criação (segundos Unix).
    @param incluir_uso Se True, emite o chunk final de `usage`.
    @param modelo_resposta ID real do modelo ativo ecoado em `model`.
    @return Iterador de blocos SSE, terminando em `data: [DONE]`.
    @llmdoc Mesmo tratamento de erro do fluxo de chat. O raciocínio sai em chunks com `text`
        vazio e `reasoning_content` em `choices[0]`, fora do `text`.
    """
    def chunk(texto: str, motivo: str | None, raciocinio: str = "") -> dict:
        """Monta um chunk `text_completion`.

        @param texto Texto do chunk.
        @param motivo `finish_reason`, ou None antes do fim.
        @param raciocinio Trecho do raciocínio; vazio não acrescenta `reasoning_content`.
        @return Corpo do chunk.
        @llmdoc Função interna do fluxo legado.
        """
        escolha = {"index": 0, "text": texto, "logprobs": None, "finish_reason": motivo}
        if raciocinio:
            escolha["reasoning_content"] = raciocinio
        return {"id": identificador, "object": "text_completion", "created": criado, "model": modelo_resposta,
                "choices": [escolha]}

    try:
        for evento in geracao.eventos():
            if evento.get("delta") and evento["tipo"] == "raciocinio":
                yield _bloco_sse(chunk("", None, evento["delta"]))
            elif evento.get("delta"):
                yield _bloco_sse(chunk(evento["delta"], None))
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield _bloco_sse(chunk("", geracao.motivo))
    if incluir_uso:
        yield _bloco_sse({"id": identificador, "object": "text_completion", "created": criado, "model": modelo_resposta,
                          "choices": [], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados),
                          "timings": geracao.timings()})
    yield _bloco_sse("[DONE]")


def completions(contexto: dict) -> dict:
    """Manipulador de `POST /v1/completions` (legado, só texto).

    @param contexto Contexto da rota.
    @return `Resposta` JSON (`text_completion` ou erro) ou SSE.
    @llmdoc O `prompt` vai ao motor como uma única mensagem `user`, porque a interface
        do motor só recebe mensagens; vale o mesmo controle de raciocínio do chat (`enable_thinking`
        falso por padrão no `MotorReal`, ou ligado quando o pedido/motor abre `<think>`), e eventual
        raciocínio separado pelo motor sai em `choices[0].reasoning_content` (ausente quando
        não houve) e nunca em `text`. O pedido é conferido no motor antes de gerar, como no chat, e
        o fluxo sai por `intercalar_manter_vivo`, como no chat.
    """
    try:
        corpo = _exigir_corpo(contexto)
        prompt = _prompt_legado(corpo)
        parametros = _parametros_comuns(corpo)
        identificador = _novo_id("cmpl")
        modelo_ativo = id_modelo_ativo(contexto.get("motor"))
        pedido = _montar_pedido(identificador, "", [{"papel": "user", "conteudo": prompt}], parametros,
                                modelo_ativo=modelo_ativo)
        _conferir_no_motor(contexto["motor"], pedido)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    geracao = _Geracao(contexto["motor"], pedido)
    if parametros["fluxo"]:
        return {"status": 200, "cabecalhos": {},
                "sse": intercalar_manter_vivo(_fluxo_legado(geracao, identificador, criado,
                                                            parametros["incluir_uso"], modelo_ativo))}
    try:
        eventos = list(geracao.eventos())
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    escolha = {"index": 0, "text": _juntar(eventos, "texto"), "logprobs": None, "finish_reason": geracao.motivo}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        escolha["reasoning_content"] = raciocinio
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "text_completion", "created": criado, "model": modelo_ativo,
        "choices": [escolha], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados),
        "timings": geracao.timings()}}


def modelos(contexto: dict) -> dict:
    """Manipulador de `GET /v1/models`.

    @param contexto Contexto da rota (usa `motor` e `controlador_modelos` quando presentes).
    @return Lista no formato da OpenAI com os IDs reais dos modelos Qwen (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`).
    @throws Exception falha de `motor.estado()` (por exemplo `ValueError` de campos do modo `-fast` inválidos), que o
            núcleo devolve como 500: listar o modelo padrão como ativo seria mentir sobre o motor.
    @llmdoc O modelo ativo sempre aparece em primeiro lugar (`ativo: true`); nunca expõe `mk395` como modelo.
    """
    motor = contexto.get("motor") if isinstance(contexto, dict) else None
    estado = motor.estado() if motor is not None else None
    controlador = (contexto.get("controlador_modelos") if isinstance(contexto, dict) else None) or ControladorTrocaModelo()
    # Campos padrão da OpenAI (`id`, `object`, `created`, `owned_by`) ficam; os extras do NAPKIN saem em inglês, nas
    # chaves e no modo do motor (`modelo_ativo.modo`).
    itens = valores_em_ingles(controlador.listar_modelos_openai(estado), CAMINHOS_MODELOS_OPENAI)
    return {"status": 200, "cabecalhos": {}, "json": {"object": "list", "data": chaves_em_ingles(itens)}}


def saude(contexto: dict) -> dict:
    """Manipulador de `GET /health`.

    @param contexto Contexto da rota (usa `motor`).
    @return 200 com `{"status": "ok", "engine": <estado>, "queue": <fila>}`, com o estado em inglês
            (`valor_publico_en("estado_motor", ...)`: `idle`, `reading`, `generating`...); 503 em erro no formato da
            OpenAI.
    @llmdoc Motor não saudável (`motor_saudavel`, o mesmo predicado que segura a conclusão da troca de modelo) ou
            exceção em `estado()` responde 503.
    """
    try:
        estado = contexto["motor"].estado()
    except Exception as excecao:
        return _resposta_erro(ErroOpenAI(503, f"Engine unavailable: {excecao}", tipo="server_error",
                                         codigo="engine_unavailable"))
    situacao = estado.get("estado")
    if not motor_saudavel(estado):
        return _resposta_erro(ErroOpenAI(503, "The engine is in an error state.", tipo="server_error",
                                         codigo="engine_unavailable"))
    return {"status": 200, "cabecalhos": {},
            "json": {"status": "ok", "engine": valor_publico_en("estado_motor", situacao),
                     "queue": chaves_em_ingles(estado.get("fila"))}}


def registrar_rotas(rotas: Any) -> None:
    """Registra as rotas OpenAI no roteador do núcleo.

    @param rotas Módulo ou objeto com `registrar(metodo, caminho, funcao)`.
    @return None
    @llmdoc Ponto de entrada do tradutor, chamado pelo núcleo na subida.
    """
    rotas.registrar("POST", "/v1/chat/completions", chat_completions)
    rotas.registrar("POST", "/v1/completions", completions)
    rotas.registrar("GET", "/v1/models", modelos)
    rotas.registrar("GET", "/health", saude)
