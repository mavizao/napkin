"""IDs já calculados dos trechos de um prompt, para a volta de uma conversa só tokenizar o que é novo.

Responsabilidades:
- guardar os IDs de cada trecho de texto, com despejo do menos usado;
- cortar o texto do chat template no começo de cada mensagem, onde o corte não muda nenhum ID.

@package napkin.server.motor
@llmdoc Uma conversa volta inteira a cada pedido, e a contagem de tokens a manda de novo. O trecho é a chave, então o
        resultado é sempre o do próprio texto: não há validade nem invalidação a controlar.
"""
from __future__ import annotations

import threading
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterable

#: Tokens guardados ao todo: o dobro de quatro vagas de 131.072 tokens.
TOKENS_GUARDADOS = 1 << 20
#: Marca que abre cada mensagem no chat template dos Qwen.
MARCA_MENSAGEM = "<|im_start|>"


class CacheTrechos:
    """IDs dos trechos vistos por último.

    @llmdoc Seguro entre threads. O cálculo corre fora da trava: dois pedidos com o mesmo trecho novo podem calculá-lo duas
            vezes, com o mesmo resultado.
    """

    def __init__(self, codificar: Callable[[str], Iterable[int]]) -> None:
        """Cria o cache vazio.

        @param codificar tokenizador de um trecho (texto → IDs), sem estado.
        @return None
        """
        self._codificar = codificar
        self._trava = threading.Lock()
        self._trechos: OrderedDict[str, array] = OrderedDict()
        self._tokens = 0

    def ids(self, trecho: str) -> array:
        """IDs de um trecho, calculados só na primeira vez.

        @param trecho texto do trecho.
        @return array IDs de 32 bits; quem chama não o altera.
        @throws a exceção do tokenizador; nada é guardado nesse caso.
        """
        with self._trava:
            guardado = self._trechos.get(trecho)
            if guardado is not None:
                self._trechos.move_to_end(trecho)
                return guardado
        novo = array("i", self._codificar(trecho))
        with self._trava:
            if trecho not in self._trechos:
                self._trechos[trecho] = novo
                self._tokens += len(novo)
                while self._tokens > TOKENS_GUARDADOS and len(self._trechos) > 1:
                    self._tokens -= len(self._trechos.popitem(last=False)[1])
        return novo


class CodificadorMensagens:
    """Tokenizador do texto de um chat template que reaproveita as mensagens já vistas.

    @llmdoc O tokenizador separa o texto em cada token adicionado antes da normalização e da BPE. Cortar no começo de
            `<|im_start|>` dá, por isso, os mesmos IDs do texto inteiro, desde que nenhum outro token adicionado possa cobrir
            esse ponto (`_corte_exato`).
    """

    def __init__(self, tokenizador) -> None:
        """Prepara o cache sobre um tokenizador aberto.

        @param tokenizador `tokenizers.Tokenizer`.
        @return None
        """
        self._corta = _corte_exato(tokenizador)
        self._cache = CacheTrechos(lambda trecho: tokenizador.encode(trecho, add_special_tokens=False).ids)

    def __call__(self, texto: str) -> list[int]:
        """IDs do texto inteiro.

        @param texto texto já com o template; os especiais vêm escritos nele.
        @return list[int] lista nova, de quem chama.
        @throws a exceção do tokenizador.
        """
        ids: list[int] = []
        inicio = 0
        while self._corta and (corte := texto.find(MARCA_MENSAGEM, inicio + 1)) >= 0:
            ids.extend(self._cache.ids(texto[inicio:corte]))
            inicio = corte
        ids.extend(self._cache.ids(texto[inicio:]))
        return ids


def _corte_exato(tokenizador) -> bool:
    """Diz se cortar o texto antes de cada `<|im_start|>` preserva os IDs.

    @param tokenizador `tokenizers.Tokenizer`.
    @return bool falso quando a marca não é um token adicionado literal, ou quando outro token adicionado pode cobrir o
            começo dela ou absorver os espaços em volta.
    """
    adicionados = list(tokenizador.get_added_tokens_decoder().values())
    if not any(t.content == MARCA_MENSAGEM and not (t.normalized or t.single_word or t.lstrip or t.rstrip) for t in adicionados):
        return False
    for token in adicionados:
        if token.content == MARCA_MENSAGEM:
            continue
        if token.rstrip or token.lstrip or MARCA_MENSAGEM in token.content:
            return False
        if any(token.content.endswith(MARCA_MENSAGEM[:n]) for n in range(1, len(MARCA_MENSAGEM))):
            return False
    return True
