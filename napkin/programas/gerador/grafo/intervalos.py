"""Índice de intervalos para inferência eficiente de conflitos no construtor.

Não é usado pelo auditor: a validação faz uma varredura independente com heap
para descobrir faixas sobrepostas.

R38 (D-R38-1 c): o treap recursivo foi trocado por classes de comprimento. Cada faixa
distinta entra na classe `k = (fim - inicio).bit_length()`, isto é, comprimento em
[2^(k-1), 2^k). Em cada classe, uma lista ordenada pelo início (bisect, em C). Uma
faixa da classe k só sobrepõe [inicio, fim) se o seu início estiver em
(inicio - 2^k, fim); a varredura percorre só essa janela e filtra `fim > inicio`.

O contrato é o mesmo: o multiconjunto de valores das faixas que sobrepõem a consulta.
A ordem da consulta não é contrato, porque o construtor ordena os ids. Os grafos e o
MKG1 ficam byte-idênticos (tests/test_grafo_sha_r38.py).
"""
from bisect import bisect_left, bisect_right

_PEDACO = 512  # R42: pedaço máximo (após divisão) de cada lista ordenada por classe


class _Classe:
    """Lista ordenada pelo início em pedaços (inserção O(√n) em vez de O(n)).

    R42: com B8T4 do nível 5 a lista única por classe chegava a dezenas de milhares de faixas
    e `list.insert` (memmove) dominava a montagem da lista de tarefas. Mesmo conteúdo, mesma consulta.
    """
    __slots__ = ('inicios', 'entradas', 'minimos')

    def __init__(self):
        self.inicios = [[]]   # pedaços de inícios, cada um ordenado; concatenados = ordem global
        self.entradas = [[]]  # (fim, valores) na mesma ordem
        self.minimos = [0]    # primeiro início de cada pedaço (pedaço 0: sem uso)

    def adicionar(self, inicio, entrada):
        inicios, entradas = self.inicios, self.entradas
        ultimo = inicios[-1]
        if not ultimo or inicio >= ultimo[-1]:  # caso comum: faixas em ordem crescente
            if len(ultimo) < 2 * _PEDACO:
                ultimo.append(inicio)
                entradas[-1].append(entrada)
                if len(inicios) > 1 and len(ultimo) == 1:
                    self.minimos[-1] = inicio
                return
            c = len(inicios) - 1
        else:
            c = max(0, bisect_right(self.minimos, inicio, 1) - 1)
        pi, pe = inicios[c], entradas[c]
        j = bisect_right(pi, inicio)
        pi.insert(j, inicio)
        pe.insert(j, entrada)
        if c and j == 0:
            self.minimos[c] = inicio
        if len(pi) > 2 * _PEDACO:
            inicios[c + 1:c + 1] = [pi[_PEDACO:]]
            entradas[c + 1:c + 1] = [pe[_PEDACO:]]
            del pi[_PEDACO:], pe[_PEDACO:]
            self.minimos.insert(c + 1, inicios[c + 1][0])

    def janela(self, baixo, alto, inicio, saida):
        """Estende `saida` com os valores de início em (baixo, alto) e fim > inicio."""
        inicios, entradas, minimos = self.inicios, self.entradas, self.minimos
        c = max(0, bisect_right(minimos, baixo, 1) - 1)
        n = len(inicios)
        while c < n:
            pi = inicios[c]
            if c and pi[0] >= alto:
                break
            hi = bisect_left(pi, alto)
            lo = bisect_right(pi, baixo, 0, hi)
            pe = entradas[c]
            for j in range(lo, hi):
                f, valores = pe[j]
                if f > inicio:
                    saida.extend(valores)
            if hi < len(pi):
                break
            c += 1


class Intervalos:
    """Faixas distintas com a multiplicidade dos valores conservada.

    Repetir uma faixa acrescenta um valor, sem criar outra entrada no índice.
    """
    def __init__(self):
        self._por_faixa = {}
        self._classes = {}  # k -> _Classe (inícios ordenados em pedaços, [(fim, valores)] na mesma ordem)

    def adicionar(self, inicio, fim, valor):
        chave = (inicio, fim)
        existente = self._por_faixa.get(chave)
        if existente is not None:
            existente.append(valor)
            return
        valores = [valor]
        self._por_faixa[chave] = valores
        k = (fim - inicio).bit_length()
        classe = self._classes.get(k)
        if classe is None:
            classe = self._classes[k] = _Classe()
        classe.adicionar(inicio, (fim, valores))

    def sobrepostos(self, inicio, fim):
        """Valores das faixas que sobrepõem [inicio, fim) (multiconjunto; a ordem não é contrato)."""
        saida = []
        for k, classe in self._classes.items():
            classe.janela(inicio - (1 << k), fim, inicio, saida)
        return saida
