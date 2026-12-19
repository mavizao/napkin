"""Montagem do texto em fluxo a partir dos IDs gerados, com as sequências de parada do pedido.

Responsabilidades:
- Decodificar incrementalmente os IDs gerados em O(1) amortizado (sem partir caractere UTF-8) e liberar só o texto
  que não pode mais virar o início de uma sequência de parada.
- Cortar o texto antes da primeira parada encontrada e liberar o retido no fim da geração.

@package napkin.server.motor
@llmdoc `MontadorTexto` é comum ao motor real de lote 1 (`real.py`) e ao caminho em lote (`condutor_lote.py`): a
        mesma sequência de IDs dá o mesmo texto nos dois.
"""

from __future__ import annotations


class MontadorTexto:
    """Texto em fluxo dos IDs gerados, com retenção do que pode ser início de uma sequência de parada.

    @llmdoc Decodifica incrementalmente os tokens pendentes (não parte UTF-8) e só libera texto que não pode mais
            virar parada.
    """

    def __init__(self, tokenizador, paradas: list[str]):
        """Prepara o acumulado.

        @param tokenizador objeto com `decodificar(ids)`.
        @param paradas sequências de parada (vazias são ignoradas).
        @return None
        @llmdoc Sem paradas, cada token libera o texto novo inteiro.
        """
        self.tokenizador = tokenizador
        self.paradas = [p for p in paradas if p]
        self.ids: list[int] = []
        self._pendentes: list[int] = []
        self.texto = ""
        self.emitido = 0

    def adicionar(self, token: int) -> tuple[str, bool]:
        """Acrescenta um ID gerado em custo O(1) amortizado.

        @param token ID não EOS.
        @return tuple (delta de texto liberado, True se uma parada foi encontrada).
        @llmdoc Decodifica apenas o trecho pendente (1 token no caso comum; até 6 tokens para UTF-8 multibyte
                dividido entre tokens) e só recorre ao acumulado completo se U+FFFD persistir. Com parada encontrada,
                o delta vai até antes dela e o restante é descartado.
        """
        self.ids.append(token)
        self._pendentes.append(token)
        trecho = self.tokenizador.decodificar(self._pendentes)
        if "\ufffd" in trecho:
            if len(self._pendentes) < 6:
                return "", False
            novo = self.tokenizador.decodificar(self.ids)
            if novo.endswith("\ufffd"):
                return "", False
            self.texto = novo
            self._pendentes.clear()
        else:
            self.texto += trecho
            self._pendentes.clear()
        novo = self.texto
        achados = [i for i in (novo.find(p, self.emitido) for p in self.paradas) if i >= 0]
        if achados:
            corte = min(achados)
            delta = novo[self.emitido:corte]
            self.emitido = corte
            return delta, True
        retido = 0
        for parada in self.paradas:
            for tamanho in range(min(len(parada) - 1, len(novo) - self.emitido), 0, -1):
                if novo.endswith(parada[:tamanho]):
                    retido = max(retido, tamanho)
                    break
        fim = len(novo) - retido
        delta = novo[self.emitido:fim]
        self.emitido = fim
        return delta, False

    def concluir(self) -> str:
        """Libera o texto retido no fim da geração sem parada.

        @return str restante.
        @llmdoc Se restarem IDs pendentes (caractere multibyte cortado pelo fim), decodifica o acumulado inteiro
                (saindo como U+FFFD); caso contrário libera direto o texto retido.
        """
        if self._pendentes:
            self.texto = self.tokenizador.decodificar(self.ids)
            self._pendentes.clear()
        delta = self.texto[self.emitido:]
        self.emitido = len(self.texto)
        return delta
