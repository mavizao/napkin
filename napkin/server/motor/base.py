"""Interface comum dos motores de inferência do servidor HTTP do mk395.

Responsabilidades:
- Definir a classe abstrata `Motor`, o contrato que o motor simulado e o adaptador do motor real seguem.
- Fixar os nomes válidos de tipo de evento, fase, motivo de fim e estado, para que núcleo e tradutores não
  dependam de strings soltas.
- Documentar o formato do `pedido`, dos eventos devolvidos por `gerar` e do dicionário de `estado()`.
- Conferir o contexto e a saída máxima do pedido (`orcamento_saida`) e representar a recusa antes da troca
  (`PedidoInvalido`).
- Somar os tokens de imagem enquanto o tradutor lê as imagens (`OrcamentoImagens`, com os limites de
  `Motor.limites_imagem`).

Contrato (o do `CONTRATO.md` de 19/11/2026, mais a conferência prévia, o raciocínio separado, a chamada de
ferramentas e a saída máxima de `SAIDA_MAXIMA` tokens):

`pedido`::

    {"id": "req_01", "sistema": "texto opcional",
     "mensagens": [{"papel": "user|assistant|tool", "conteudo": "texto ou partes"}],
     "max_tokens": 1024, "temperatura": 0.0, "parar": ["</fim>"], "modelo": "Qwen3.8-Flash-Next",
     "ferramentas": [{"type": "function", "function": {"name", "description", "parameters"}}],
     "escolha_ferramenta": {"tipo": "auto|obrigatoria|especifica", "nome": "só na específica"},
     "chamada_unica": false}

- `conteudo` é texto ou, quando a mensagem `user` ou `tool` traz imagem, a lista de partes na ordem da mensagem:
  `{"tipo": "texto", "texto"}` e `{"tipo": "imagem", "imagem": ImagemPreparada}` (`motor/visao.py`, já
  pré-processada pelo tradutor). Motor que não lê imagem recusa com `PedidoInvalido` `visao_ausente`. O tradutor lê
  as imagens com um `OrcamentoImagens` do motor (`limites_imagem`), que recusa antes de decodificar a imagem que
  passaria do limite.
- `ferramentas` (opcional) vai ao chat template como `tools`, na forma que ele consome; ausente = sem ferramentas.
- `escolha_ferramenta` (opcional, ausente ou None = `{"tipo": "auto"}`): `obrigatoria` e `especifica` forçam o começo
  da resposta do assistente com `<tool_call>\\n` ou `<tool_call>\\n<function=NOME>\\n` e desligam o raciocínio do
  template nesse pedido; exigem `ferramentas`, e o nome da específica tem de estar nela.
- `chamada_unica` (opcional, booleano, ausente = falso): verdadeiro quando o cliente aceita no máximo uma chamada
  (`disable_parallel_tool_use` da Anthropic, `parallel_tool_calls: false` da OpenAI); só a primeira chamada vira
  evento e as demais são descartadas, com o motivo em `diagnostico_ferramentas`.
- Mensagem do assistente pode trazer `"chamadas": [{"id", "nome", "argumentos": {...}}]` (chamadas feitas no turno);
  mensagem `{"papel": "tool", "conteudo": "resultado em texto", "id_chamada": "..."}` responde a uma chamada pendente
  da última mensagem do assistente com chamadas. Validação em `ferramentas.validar_historico`.

`max_tokens` é opcional: ausente, a saída vai até `MAX_TOKENS_PADRAO`, limitada ao que o prompt deixa livre no
contexto (`orcamento_saida`). Presente, sofre clamp monotônico ao teto `SAIDA_MAXIMA` (`32.000` tokens, evitando
recusa 400 de clientes que pedem `64.000+`) e o prompt mais o limite efetivo têm de caber no contexto do motor,
senão o pedido é recusado com `PedidoInvalido` (`contexto_excedido`).

Eventos de `gerar`, nesta ordem:

1. Um `{"tipo": "inicio", "id", "tokens_prompt", "tokens_reaproveitados"}`.
2. Zero ou mais `{"tipo": "fase", "fase": "lendo", "progresso": 0.0..1.0}` durante o prefill.
3. Um `{"tipo": "fase", "fase": "gerando"}` quando o decode começa.
4. Com o prompt terminando em `<think>` aberto, zero ou mais `{"tipo": "raciocinio", "delta": "..."}` com o
   raciocínio do modelo (tudo antes de `</think>`, sem a tag; `raciocinio.separar_raciocinio`). Depois, zero ou mais
   `{"tipo": "texto", "delta": "..."}` e, com `ferramentas`, `{"tipo": "chamada", "id", "nome", "argumentos"}`
   intercalados na ordem em que aparecem na resposta. A concatenação dos deltas de `texto` é a resposta sem o
   raciocínio, sem a sequência de parada que encerrou a geração e sem os trechos que viraram chamada; `id` é
   hexadecimal (os tradutores acrescentam o prefixo da API) e `argumentos` já vem convertido pelo schema da
   ferramenta.
5. Um `{"tipo": "fim", "motivo", "tokens_saida", "metricas"}`, com `motivo` em `MOTIVOS_FIM` e `metricas` com
   as chaves de `CHAVES_METRICAS`. `motivo` é `chamada` quando houve ao menos uma chamada e a geração não parou
   por `max_tokens`. Se algum trecho `<tool_call>` não pôde ser interpretado e voltou como texto, ou foi descartado
   por `chamada_unica`, o `fim` traz `diagnostico_ferramentas` (lista com o motivo de cada caso, sem o valor gerado).

Em qualquer ponto o gerador pode emitir `{"tipo": "erro", "mensagem": "..."}`; o erro é sempre o último
evento (não vem `fim` depois dele). O pedido recusado antes do `inicio`, sem tocar no motor, sai como
`{"tipo": "erro", "mensagem", "pedido_invalido": True, "recusa"}`, com `recusa` em `RECUSAS`; os tradutores
devolvem 400 e a fila registra 400. As mesmas recusas saem antes da fila por `conferir_pedido`, que os tradutores
chamam antes de abrir a resposta, para que o 400 valha também em fluxo. A recusa do próprio motor (`recusa_motor`)
usa o mesmo evento, mas chega depois do `inicio`: o motor só a dá à primeira linha da troca, sem mudar de estado, e a
troca termina limpa. O motor declara em `capacidade` (atributo opcional; ausente, 1) quantas gerações atende ao mesmo
tempo; a fila FIFO de vários clientes fica no núcleo (`nucleo/fila.py`), que admite até `capacidade` gerações. No
lote (motor real com 2 ou 4 vagas ou com o perfil de lote de uma vaga, ou simulado em lote) a recusa `recusa_motor` vale só para a requisição da vaga
recusada.
Se quem consome fechar o gerador antes do fim (cliente desconectou), o motor libera o estado e volta a
`ocioso`.

@package napkin.server.motor
@llmdoc Contrato abstrato do motor (gerar, conferir_pedido, estado, contar_tokens), constantes de eventos, fases,
        motivos e estados que o núcleo, os tradutores, o motor simulado e o adaptador do motor real compartilham, e a
        conferência de contexto e de saída máxima com a recusa `PedidoInvalido`, comum aos dois motores.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

TIPOS_EVENTO = ("inicio", "fase", "raciocinio", "texto", "chamada", "fim", "erro")
FASES = ("lendo", "gerando")
MOTIVOS_FIM = ("fim_turno", "max_tokens", "parada", "chamada")
ESTADOS = ("ocioso", "lendo", "gerando", "fila", "erro")
PAPEIS = ("user", "assistant", "tool")
CHAVES_METRICAS = (
    "prefill_tok_s",
    "decode_tok_s",
    "ttft_ms",
    "tempo_por_token_ms",
    "mtp_aceitacao",
    "engram_faltas",
    "engram_espera_ms",
    "duracao_ms",
)
CONTEXTO_MAX_PADRAO = 131072
MODELO_PADRAO = "Qwen3.8-Flash-Next"
MODOS_GDN_MXFP4 = {
    "0": 0, "nao": 0,
    "1": 1, "sim": 1,
    "2": 2, "sem_ab": 2,
    "3": 3, "out": 3,
    "4": 4, "out_miolo": 4,
    "5": 5, "qsa_sem_ab": 5,
    "6": 6, "qsa_sem_ab_moe_int8": 6,
}
"""Valores aceitos em `gdn_mxfp4=` e `MK395_GDN_MXFP4`, mapeados ao código numérico canônico (0..6)."""
NOMES_MODO_GDN_MXFP4 = {0: "nao", 1: "sim", 2: "sem_ab", 3: "out", 4: "out_miolo", 5: "qsa_sem_ab", 6: "qsa_sem_ab_moe_int8"}
"""Nome canônico de cada código de `MODOS_GDN_MXFP4`."""
MODO_FAST_PADRAO_POR_MODELO = {
    "qwen3.8-flash-next": 1,
    "qwen4-35b-a3b": 3,
    "mistral-5-nano": 6,
}
"""Código `gdn_mxfp4` padrão inicial do modo `-fast` oficial de cada modelo."""
MODOS_FAST_OFICIAIS_POR_MODELO = {
    "qwen3.8-flash-next": (1, 6),
    "qwen4-35b-a3b": (3,),
    "mistral-5-nano": (6,),
}
"""Códigos `gdn_mxfp4` validados para o ID público `<id_base>-fast` de cada família."""
SUFIXO_MODO_FAST = "-fast"


def interpretar_modo_gdn_mxfp4(valor: object) -> int:
    """Converte um valor de opção `gdn_mxfp4` (texto, inteiro ou booleano) no código canônico 0..6.

    @param valor Texto (`"0"`..`"6"`, `"nao"`, `"sim"`, `"sem_ab"`, `"out"`, `"out_miolo"`, `"qsa_sem_ab"`,
           `"qsa_sem_ab_moe_int8"`), int ou bool.
    @return int Código numérico em 0..6.
    @throws ValueError Se o valor não corresponder a um modo admitido.
    @llmdoc Mantém paridade exata com `interpretar_gdn_mxfp4` em `host_win/leiaute_pesos.h`.
    """
    if valor is None:
        return 0
    if isinstance(valor, bool):
        return 1 if valor else 0
    if isinstance(valor, int):
        if valor in NOMES_MODO_GDN_MXFP4:
            return valor
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), valor))
    chave = str(valor).strip().lower()
    if not chave:
        return 0
    if chave in MODOS_GDN_MXFP4:
        return MODOS_GDN_MXFP4[chave]
    raise ValueError("invalid gdn_mxfp4 mode: %r" % (valor,))


def id_no_modo_gdn(id_base: str, modo: int) -> str:
    """Computa o ID público do modelo para um código `gdn_mxfp4` (0..6).

    @param id_base ID base do modelo no modo padrão INT8 (ex.: `Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @param modo Código numérico de `NOMES_MODO_GDN_MXFP4` (0..6).
    @return str `id_base` no modo 0; `<id_base>-fast` nos modos `-fast` oficiais do modelo (`1` ou `6` para
            Flash-Next, `3` para Qwen4-35B-A3B, `6` para Mistral-5-Nano); `<id_base>-fast-<nome>` para outros modos parciais.
    @throws ValueError Se `modo` estiver fora de `NOMES_MODO_GDN_MXFP4`.
    @llmdoc Evita expor `mk395` e distingue o modo normal INT8 do modo opt-in `-fast` no catálogo e na API.
    """
    if isinstance(modo, bool) or modo not in NOMES_MODO_GDN_MXFP4:
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), modo))
    if modo == 0:
        return id_base
    chave = id_base.strip().lower()
    modos_oficiais = MODOS_FAST_OFICIAIS_POR_MODELO.get(
        chave,
        (MODO_FAST_PADRAO_POR_MODELO.get(chave, 1),),
    )
    if modo in modos_oficiais:
        return id_base + SUFIXO_MODO_FAST
    return id_base + SUFIXO_MODO_FAST + "-" + NOMES_MODO_GDN_MXFP4[modo].replace("_", "-")
MAX_TOKENS_PADRAO = 16384
"""Limite de saída quando o pedido vem sem `max_tokens` (`16.384` tokens por padrão, ainda limitado ao que resta do
contexto). `max_tokens` explícito é limitado por `SAIDA_MAXIMA` (`32.000`) e pelo contexto."""
SAIDA_MAXIMA = 32000
"""Teto efetivo de saída por requisição (32.000 tokens); valores maiores de `max_tokens` sofrem clamp monotônico para este teto em `orcamento_saida`."""
RECUSA_CONTEXTO_EXCEDIDO = "contexto_excedido"
RECUSA_SAIDA_EXCEDIDA = "saida_excedida"
"""Código legado de recusa preservado na tabela de tradução HTTP 400 dos tradutores (compatibilidade do contrato)."""
RECUSA_MOTOR = "recusa_motor"
"""O motor respondeu `recusado <motivo>` à primeira linha da troca, antes de mudar de estado, e saiu com código 0."""
RECUSA_VISAO_AUSENTE = "visao_ausente"
"""O pedido traz imagem e o motor não lê imagem (motor simulado, modo de uma vaga fora do lote ou perfil de lote cujo
argv não traz `imagem_linhas_max`): recusa explícita, a imagem nunca é descartada em silêncio."""
RECUSA_IMAGEM_EXCEDIDA = "imagem_excedida"
"""As imagens do pedido somam mais tokens do que a troca aceita por requisição (`imagem_linhas_max`)."""
RECUSAS = (RECUSA_CONTEXTO_EXCEDIDO, RECUSA_SAIDA_EXCEDIDA, RECUSA_MOTOR, RECUSA_VISAO_AUSENTE, RECUSA_IMAGEM_EXCEDIDA)


def recusa_sem_visao(motor: str) -> "PedidoInvalido":
    """Recusa `visao_ausente` de um motor que só lê texto.

    @param motor nome do motor para a mensagem (em inglês), por exemplo `simulated engine`.
    @return PedidoInvalido pronto para levantar.
    @llmdoc Ponto único da mensagem: a mesma na conferência, na contagem e no orçamento de imagens dos tradutores.
    """
    return PedidoInvalido(RECUSA_VISAO_AUSENTE, "images are not supported by the %s; it only reads text" % motor)


def exigir_texto(mensagens, motor: str) -> None:
    """Recusa o pedido com imagem num motor que só lê texto.

    @param mensagens lista `mensagens` do pedido.
    @param motor nome do motor para a mensagem (em inglês).
    @return None quando todo conteúdo é texto.
    @throws PedidoInvalido `visao_ausente` quando alguma mensagem traz conteúdo em partes (texto e imagem).
    @llmdoc Usada pelos motores simulados na conferência, na geração e na contagem, antes de qualquer serialização
            do conteúdo: o conteúdo em partes só existe com imagem.
    """
    if isinstance(mensagens, list) and any(isinstance(m, dict) and isinstance(m.get("conteudo"), list)
                                           for m in mensagens):
        raise recusa_sem_visao(motor)


class OrcamentoImagens:
    """Tokens de imagem de um pedido, somados à medida que o tradutor lê cada imagem, contra os limites do motor.

    @llmdoc Um por requisição, criado pelo tradutor com o motor da rota. A primeira imagem pede os limites ao motor
            (`Motor.limites_imagem`, que já recusa `visao_ausente` no motor sem visão); cada imagem reserva os tokens
            dela pelo tamanho do cabeçalho, antes de decodificar os pixels (`visao.imagem_de_bytes`), então a recusa
            `imagem_excedida` ou `contexto_excedido` sai antes de decodificar a imagem que passou do limite, e nenhuma
            das seguintes chega a ser lida. A conferência completa (texto incluído) continua sendo a do motor
            (`conferir_pedido`); esta só corta cedo o que nunca caberia.
    """

    def __init__(self, motor: "Motor", so_contagem: bool = False) -> None:
        """Guarda o motor, sem consultá-lo.

        @param motor motor da rota (`limites_imagem`).
        @param so_contagem verdadeiro no `count_tokens`: o tradutor lê só o cabeçalho de cada imagem
               (`visao.imagem_de_bytes` com `so_cabecalho`), com as mesmas recusas e a mesma conta de tokens, sem
               decodificar os pixels.
        @return None
        @llmdoc O pedido só de texto nunca consulta o motor.
        """
        self._motor = motor
        self.so_contagem = so_contagem
        self._limites: tuple[int, int] | None = None
        self.tokens = 0
        self.imagens = 0

    @property
    def formato_visao(self) -> str:
        """Formato de pré-processamento de imagem do motor ativo (`"qwen"` ou `"pixtral"`).

        @return str `"pixtral"` no Mistral 5 Nano; `"qwen"` nos demais motores.
        @llmdoc Consultado pelos tradutores HTTP antes de decodificar/redimensionar cada imagem, garantindo uma única
                reamostragem a partir do original e contagem de orçamento coerente com o modelo servido.
        """
        fn = getattr(self._motor, "formato_visao", None)
        return str(fn()) if callable(fn) else "qwen"

    def reservar(self, tokens: int) -> None:
        """Soma os tokens de mais uma imagem e confere o total.

        @param tokens tokens `<|image_pad|>` da imagem (`visao.tokens_da_imagem`).
        @return None quando o total ainda cabe.
        @throws PedidoInvalido `visao_ausente` do motor sem visão (na primeira imagem); `imagem_excedida` com a soma
                acima do limite de tokens de imagem por requisição; `contexto_excedido` quando as imagens sozinhas,
                com o início e o fim de visão de cada uma (2 tokens), já ocupam o contexto inteiro.
        @llmdoc A mensagem diz que a soma é parcial (as imagens lidas até aqui), porque as seguintes não são lidas.
        """
        if self._limites is None:
            self._limites = self._motor.limites_imagem()
        maximo_imagem, contexto_max = self._limites
        self.tokens += tokens
        self.imagens += 1
        if self.tokens > maximo_imagem:
            raise PedidoInvalido(RECUSA_IMAGEM_EXCEDIDA, "the first %d images of this request already take %d tokens, "
                                                         "above the engine limit of %d image tokens per request; send "
                                                         "fewer or smaller images"
                                 % (self.imagens, self.tokens, maximo_imagem))
        ocupados = self.tokens + 2 * self.imagens
        if ocupados >= contexto_max:
            raise PedidoInvalido(RECUSA_CONTEXTO_EXCEDIDO, "the first %d images of this request already take %d tokens "
                                                           "and leave no room in the context of %d tokens; send fewer "
                                                           "or smaller images"
                                 % (self.imagens, ocupados, contexto_max))


class PedidoInvalido(ValueError):
    """Pedido recusado pelo motor, antes de abrir troca ou pela recusa limpa da primeira linha da troca.

    @llmdoc Não contamina o residente e não põe o motor em `erro`: o evento de `evento()` sai com
            `pedido_invalido=True` e o motivo em `recusa`, que os tradutores devolvem como 400 e a fila registra
            com 400. A recusa `recusa_motor` (subclasse `RecusaMotor` em motor/real.py) vem depois de abrir a troca,
            que é encerrada e conferida (código 0, sem contaminação) antes de o evento sair.
    """

    def __init__(self, recusa: str, mensagem: str, tokens_necessarios: int | None = None) -> None:
        """Guarda o motivo da recusa, a mensagem e, no estouro de contexto, os tokens que o pedido precisa.

        @param recusa motivo, um de `RECUSAS`.
        @param mensagem texto para o cliente, em inglês, com os números que levaram à recusa.
        @param tokens_necessarios contexto que o pedido precisaria (prompt mais `max_tokens`, ou prompt mais 1 sem
               `max_tokens`) na recusa `contexto_excedido`; None nas outras recusas.
        @return None
        @throws ValueError motivo fora de `RECUSAS`.
        @llmdoc O motivo deixa o tradutor escolher o código público da API (por exemplo `context_length_exceeded`).
                `tokens_necessarios` deixa o núcleo dizer qual perfil de vagas do mesmo modelo caberia
                (`ControladorTrocaModelo.dica_contexto`).
        """
        if recusa not in RECUSAS:
            raise ValueError("unknown refusal reason: %r" % recusa)
        super().__init__(mensagem)
        self.recusa = recusa
        self.tokens_necessarios = tokens_necessarios

    def evento(self) -> dict:
        """Evento `erro` do contrato para esta recusa.

        @return dict {"tipo": "erro", "mensagem", "pedido_invalido": True, "recusa"} e, no estouro de contexto,
                `tokens_necessarios`.
        @llmdoc Ponto único de montagem do evento, usado pelo motor real e pelo simulado. A mensagem é só o texto em
                inglês da recusa, sem o nome da classe Python (identificador nosso, em português): os tradutores a
                repassam ao cliente no erro 400, e o motivo já vai em `recusa`.
        """
        evento = {"tipo": "erro", "mensagem": str(self), "pedido_invalido": True, "recusa": self.recusa}
        if self.tokens_necessarios is not None:
            evento["tokens_necessarios"] = self.tokens_necessarios
        return evento


def orcamento_saida(tokens_prompt: int, max_tokens: int | None, contexto_max: int) -> int:
    """Limite de tokens de saída de um pedido, com clamp monotônico em `SAIDA_MAXIMA` e conferência do contexto.

    @param tokens_prompt tokens do prompt já tokenizado.
    @param max_tokens `max_tokens` do pedido, ou None quando ausente.
    @param contexto_max tamanho do contexto do motor (o contexto carregado, no motor real).
    @return int limite efetivo de saída: quando `max_tokens` é informado, `min(max_tokens, SAIDA_MAXIMA)` desde que
            `tokens_prompt + efetivo <= contexto_max`; quando omitido, `min(MAX_TOKENS_PADRAO, contexto_max - tokens_prompt)`.
    @throws PedidoInvalido (`contexto_excedido`) quando `tokens_prompt + efetivo > contexto_max` (ou `tokens_prompt >= contexto_max`
            quando `max_tokens` é omitido).
    @llmdoc Regra estritamente monotônica: `max_tokens > SAIDA_MAXIMA` (ex.: 64.000 pedidos por clientes externos) é
            limitado a `SAIDA_MAXIMA` (32.000) em vez de ser recusado com 400, mantendo a conferência de contexto
            consistente para todo `max_tokens` e preservando `RECUSA_SAIDA_EXCEDIDA` no contrato dos tradutores.
    """
    if max_tokens is None:
        livre = contexto_max - tokens_prompt
        if livre < 1:
            raise PedidoInvalido(
                RECUSA_CONTEXTO_EXCEDIDO,
                "prompt of %d tokens fills the whole context of %d tokens and leaves no room to generate; shorten "
                "the prompt" % (tokens_prompt, contexto_max), tokens_necessarios=tokens_prompt + 1)
        return min(MAX_TOKENS_PADRAO, livre)
    efetivo = min(max_tokens, SAIDA_MAXIMA)
    soma = tokens_prompt + efetivo
    if soma > contexto_max:
        raise PedidoInvalido(
            RECUSA_CONTEXTO_EXCEDIDO,
            "prompt of %d tokens + max_tokens %d = %d tokens, above the context of %d tokens; shorten the prompt "
            "or lower max_tokens" % (tokens_prompt, efetivo, soma, contexto_max), tokens_necessarios=soma)
    return efetivo


class Motor(ABC):
    """Contrato de um motor de inferência que atende `capacidade` requisições ao mesmo tempo (1 sem o atributo).

    @llmdoc Classe base de `MotorSimulado` (motor/simulado.py) e do adaptador do motor real (motor/real.py,
            classe `MotorReal`). O núcleo só conversa com o motor por estes quatro métodos e por `iniciar_motor`,
            chamado pela rota `POST /api/motor/iniciar`.
    """

    def iniciar_motor(self) -> dict:
        """Deixa o motor pronto para o primeiro pedido (rota `POST /api/motor/iniciar`).

        @return dict {"fase": "ready"} neste contrato base.
        @llmdoc Os motores simulados não têm processo a abrir: ficam prontos na construção, por isso a base responde
                `ready`. O `MotorReal` sobrescreve e abre a troca (a sessão da DLL sobre o residente) do perfil de
                vagas carregado, pelo mesmo caminho que o primeiro pedido usaria.
        """
        return {"fase": "ready"}

    descricao_motor = "engine"
    """Nome do motor nas mensagens de recusa ao cliente (em inglês); os simulados o sobrescrevem."""

    def limites_imagem(self) -> tuple[int, int]:
        """Limites que o orçamento de imagens do tradutor confere enquanto lê as imagens (`OrcamentoImagens`).

        @return tuple (tokens de imagem por requisição, contexto por requisição).
        @throws PedidoInvalido `visao_ausente` neste contrato base: o motor só lê texto.
        @llmdoc O `MotorReal` sobrescreve: no lote com `imagem_linhas_max` devolve (N, contexto por vaga), e nos demais
                modos recusa como a geração (`_exigir_visao`). Chamado só quando o pedido traz imagem.
        """
        raise recusa_sem_visao(self.descricao_motor)

    def formato_visao(self) -> str:
        """Formato de pré-processamento de imagem suportado por este motor (`"qwen"` ou `"pixtral"`).

        @return str `"qwen"` no contrato base.
        @llmdoc O `MotorReal` sobrescreve para `"pixtral"` quando serve `mistral-5-nano`.
        """
        return "qwen"

    @abstractmethod
    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Processa um pedido e devolve os eventos da geração em ordem.

        @param pedido dict no formato do contrato: `id` (str), `sistema` (str opcional), `mensagens`
               (lista de {"papel", "conteudo", "chamadas"?, "id_chamada"?} com papel em `PAPEIS`), `max_tokens`
               (int, opcional), `temperatura` (float), `parar` (lista de str, opcional), `modelo` (str),
               `ferramentas` (opcional), `escolha_ferramenta` (opcional) e `chamada_unica` (opcional).
        @return Iterator[dict] eventos `inicio`, `fase` (lendo com progresso, depois gerando), `raciocinio` (com
                `<think>` aberto no prompt), `texto` e `chamada`, e por fim `fim`; ou `erro` como último evento em
                caso de falha.
        @throws Nenhuma exceção para falha de pedido ou do motor: a falha vira evento `erro`.
        @llmdoc Gerador consumido pelo tradutor; fechar o gerador antes do fim cancela a requisição. A interpretação
                das chamadas é a de `ferramentas.interpretar_eventos`, comum aos motores.
        """

    @abstractmethod
    def conferir_pedido(self, pedido: dict) -> None:
        """Confere, sem ocupar o motor nem abrir troca, as recusas que só dependem do tamanho do prompt e da saída.

        @param pedido dict do contrato, o mesmo que irá a `gerar`.
        @return None quando o pedido cabe no motor.
        @throws PedidoInvalido prompt mais `min(max_tokens, SAIDA_MAXIMA)` acima do contexto (`contexto_excedido` via
                `orcamento_saida`); ValueError pedido malformado, ferramentas ou histórico inválidos, ou erro do
                template.
        @llmdoc Os tradutores a chamam antes de abrir a resposta (inclusive SSE), para a recusa sair como 400. É a
                mesma preparação que `gerar` faz antes do `inicio`, que continua conferindo por conta própria.
        """

    @abstractmethod
    def estado(self) -> dict:
        """Devolve o estado instantâneo do motor, seguro para chamar de outra thread.

        @return dict com `estado` (em `ESTADOS`), `fila` (int, o motor sempre informa 0; o núcleo soma a
                fila dele), `contexto_usado` (tokens hoje no contexto), `contexto_max`, `modelo` e
                `requisicao_atual` (None quando ocioso; senão {"id", "tokens", "progresso"}, em que
                `tokens` é o tamanho do prompt e `progresso` vai de 0 a 1 na fase atual).
        @llmdoc Lido pelo núcleo em `GET /api/estado` e a cada segundo no SSE de `/api/metricas`.
        """

    @abstractmethod
    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Conta os tokens que o prompt formado por `sistema`, `mensagens` e `ferramentas` ocuparia.

        @param mensagens lista de mensagens do contrato (com `chamadas` e mensagens `tool`, se houver).
        @param sistema texto de sistema, vazio quando não há.
        @param ferramentas lista `ferramentas` do contrato, ou None sem ferramentas.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None (automática).
        @param variaveis_template `variaveis_template` do pedido (`enable_thinking`, `reasoning_effort`), ou None para
               o padrão do servidor.
        @return int número de tokens do prompt (pode ser aproximado; cada motor documenta a precisão), incluindo o
                prefixo forçado e o raciocínio desligado quando a escolha é obrigatória ou específica, como na geração.
        @throws ValueError ferramentas, escolha, histórico ou variáveis do template inválidos.
        @llmdoc Usado por `POST /v1/messages/count_tokens` e pelo campo `tokens_prompt` do evento `inicio`. O prefixo é
                o de `ferramentas.preparar_ferramentas`, a mesma função da geração; as variáveis do template são as
                mesmas que o pedido levaria a `gerar`, para a contagem casar com o `tokens_prompt` da geração também
                com o raciocínio desligado pelo pedido.
        """
