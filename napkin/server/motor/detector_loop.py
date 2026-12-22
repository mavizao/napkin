"""Detecção de laço na decodificação greedy.

@package napkin.server.motor
@llmdoc Usado pelo condutor do lote quando o pedido não desliga o `anti_loop`.
"""

from __future__ import annotations


class DetectorLoopGreedy:
    """Detector determinístico de ciclos repetitivos degenerados em decodificação greedy.

    @llmdoc Mantém janela circular dos últimos 768 token IDs gerados. Dispara somente quando:
            (1) um único token se repete >= 128 vezes consecutivas, ou
            (2) um ciclo exato de período `P` em `2..64` se repete consecutivamente `R >= 12` vezes cobrindo
                `P * R >= 384` tokens (preservando tabelas/listas legítimas de 128 entradas = 256 tokens,
                enquanto corta loops infinitos de 16k tokens). Quando dispara em `conduzir_sequencia`,
                mantém `motivo="max_tokens"` (compatível com `finish_reason="length"`/`"max_tokens"` das APIs
                OpenAI/Anthropic) e sinaliza `metricas["loop_detectado"] = True`.
    """

    JANELA_MAX = 768
    REPETICAO_UNICO = 128
    PERIODO_MAX = 64
    REPETICOES_MIN = 12
    COBERTURA_MIN = 384

    def __init__(self) -> None:
        """Inicializa histórico vazio.

        @return None
        """
        self._historico: list[int] = []
        self._corrida_unico = 0
        self._ultimo_token: int | None = None

    def alimentar(self, token_id: int) -> bool:
        """Registra um token gerado e informa se um loop degenerado foi detectado.

        @param token_id ID do token gerado.
        @return bool verdadeiro quando o loop degenerado foi confirmado.
        @llmdoc Checagem O(1) no caso comum: só varre períodos `2..64` quando o token atual coincide com
                alguma posição recente na janela.
        """
        if token_id == self._ultimo_token:
            self._corrida_unico += 1
            if self._corrida_unico >= self.REPETICAO_UNICO:
                return True
        else:
            self._ultimo_token = token_id
            self._corrida_unico = 1

        hist = self._historico
        hist.append(token_id)
        if len(hist) > self.JANELA_MAX:
            del hist[:-self.JANELA_MAX]
        n = len(hist)
        if n < self.COBERTURA_MIN:
            return False
        for p in range(2, self.PERIODO_MAX + 1):
            if hist[n - 1] != hist[n - 1 - p]:
                continue
            reps_nec = max(self.REPETICOES_MIN, (self.COBERTURA_MIN + p - 1) // p)
            total = p * reps_nec
            if n < total:
                continue
            base = n - total
            padrao = hist[n - p:]
            ok = True
            for r in range(reps_nec - 1):
                ini = base + r * p
                if hist[ini:ini + p] != padrao:
                    ok = False
                    break
            if ok:
                return True
        return False
