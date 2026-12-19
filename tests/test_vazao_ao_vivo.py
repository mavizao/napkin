"""Testes do amostrador por segundo da vazão de prefill e decode (`napkin/server/metricas/vazao_ao_vivo.py`).

Responsabilidades:
- Conferir, com estados montados à mão e relógios explícitos, a taxa por segundo de cada contador: prefill em
  blocos com os segundos pendentes preenchidos pela taxa do bloco, prefixo reaproveitado fora da conta, preparo da
  troca (`fila`) fora da fase, primeira mudança sem referência descartada.
- Conferir o lote (uma série por vaga, total somado, pedido concluído mantido com `fim`).
- Conferir a thread lendo um motor simulado de verdade e a recusa de parâmetros inválidos.

@package testes.test_vazao_ao_vivo
@llmdoc Só CPU; o teste com o motor simulado dura cerca de 2 s de parede.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from napkin.server.metricas.vazao_ao_vivo import AmostradorVazao, extrair_sequencias  # noqa: E402
from napkin.server.motor.simulado import MotorSimulado  # noqa: E402


def estado_uma_vaga(nome: str, consumidos: int | None = None, base: int | None = None,
                    tokens_saida: int | None = None, id_pedido: str = "r1") -> dict:
    """Monta um `estado()` de uma vaga com o pedido em curso.

    @param nome estado global (`lendo`, `gerando`, `fila`).
    @param consumidos tokens do prompt já enviados (a partir da base), ou None para omitir.
    @param base prefixo reaproveitado, ou None para omitir.
    @param tokens_saida tokens gerados, ou None para omitir.
    @param id_pedido id do pedido.
    @return dict no formato do motor real de uma vaga.
    @llmdoc Campos None ficam fora do dicionário, como no motor antes de chegar à fase.
    """
    req = {"id": id_pedido, "tokens": 9000}
    for chave, valor in (("consumidos", consumidos), ("base", base), ("tokens_saida", tokens_saida)):
        if valor is not None:
            req[chave] = valor
    return {"estado": nome, "requisicao_atual": req}


def sequencia(vaga: int, nome: str, consumidos: int, base: int, saida: int, id_pedido: str) -> dict:
    """Monta uma sequência da telemetria do lote.

    @param vaga vaga.
    @param nome estado da sequência (`lendo`, `gerando`...).
    @param consumidos tokens enviados (a partir da base).
    @param base prefixo reaproveitado.
    @param saida tokens gerados.
    @param id_pedido id do pedido.
    @return dict no formato de `CondutorLote._retrato` (só os campos lidos).
    @llmdoc Auxiliar dos testes de lote.
    """
    return {"id": id_pedido, "vaga": vaga, "estado": nome, "consumidos": consumidos, "base": base,
            "tokens_saida": saida}


class TesteAmostradorVazao(unittest.TestCase):
    """Taxas por segundo a partir de estados montados.

    @llmdoc Cada `registrar` recebe instante Unix e monotônico iguais (t), um por segundo.
    """

    def novo(self) -> AmostradorVazao:
        """Cria um amostrador sem thread.

        @return AmostradorVazao com leitura de estado que falha se for chamada.
        @llmdoc A thread não é iniciada; os testes chamam `registrar` direto.
        """
        def nao_ler() -> dict:
            """Leitura proibida nos testes sem thread.

            @return nunca.
            @throws AssertionError sempre.
            @llmdoc Garante que só `registrar` alimenta o amostrador.
            """
            raise AssertionError("ler_estado não deve ser chamado")
        return AmostradorVazao(nao_ler)

    def test_prefill_em_blocos_preenche_os_segundos_pendentes(self):
        """Bloco de 2048 a cada 2 s: os dois segundos recebem 1024 tok/s; o decode sai a 45 tok/s.

        @return None
        @llmdoc Durante o prefill o decode conta 0 sem `tokens_saida`; a primeira leitura do decode, ainda com 0 tokens,
                vira a referência, e o segundo seguinte mede os 45 tokens em 1 s.
        """
        a = self.novo()
        a.registrar(estado_uma_vaga("lendo", 0, 0), 100.0, 100.0)
        a.registrar(estado_uma_vaga("lendo", 0, 0), 101.0, 101.0)
        a.registrar(estado_uma_vaga("lendo", 2048, 0), 102.0, 102.0)
        a.registrar(estado_uma_vaga("lendo", 2048, 0), 103.0, 103.0)
        a.registrar(estado_uma_vaga("gerando", 4096, 0, 0), 104.0, 104.0)
        a.registrar(estado_uma_vaga("gerando", 4096, 0, 45), 105.0, 105.0)
        a.registrar(estado_uma_vaga("gerando", 4096, 0, 90), 106.0, 106.0)
        pedido = a.retrato()["pedidos"][0]
        self.assertEqual(pedido["serie"], [[101.0, 1024.0, None], [102.0, 1024.0, None], [103.0, 1024.0, None],
                                           [104.0, 1024.0, None], [105.0, None, 45.0], [106.0, None, 45.0]])
        self.assertEqual((pedido["prefill_tokens"], pedido["decode_tokens"], pedido["ativo"], pedido["fase"]),
                         (4096, 90, True, "decode"))

    def test_prefixo_reaproveitado_fica_fora_da_vazao(self):
        """Com base 4096 o contador fica em zero: 2048 calculados em 2 s dão 1024 tok/s, não 3072."""
        a = self.novo()
        a.registrar(estado_uma_vaga("lendo", 0, 0), 10.0, 10.0)
        a.registrar(estado_uma_vaga("lendo", 4096, 4096), 11.0, 11.0)
        self.assertEqual(a.retrato()["pedidos"][0]["decode_tokens"], 0)
        a.registrar(estado_uma_vaga("lendo", 6144, 4096), 12.0, 12.0)
        pedido = a.retrato()["pedidos"][0]
        self.assertEqual(pedido["serie"], [[11.0, 1024.0, None], [12.0, 1024.0, None]])
        self.assertEqual(pedido["prefill_tokens"], 2048)

    def test_preparo_da_troca_nao_entra_no_prefill(self):
        """Durante `fila` a referência desliza e salta para a primeira leitura em `lendo`: nada do preparo entra."""
        a = self.novo()
        for t in (0.0, 1.0, 2.0, 3.0):
            a.registrar(estado_uma_vaga("fila", 0, 0), t, t)
        a.registrar(estado_uma_vaga("lendo", 0, 0), 4.0, 4.0)
        a.registrar(estado_uma_vaga("lendo", 2048, 0), 5.0, 5.0)
        self.assertEqual(a.retrato()["pedidos"][0]["serie"], [[5.0, 2048.0, None]])

    def test_inicio_do_decode_nao_divide_pela_cauda_do_prefill(self):
        """Caso do review (A5): último `lendo` em 10, decode a 40 tok/s começa em 10,9.

        @return None
        @llmdoc Com 4 tokens já na primeira leitura do decode a mudança é descartada (tempo desconhecido), em vez de
                virar 4 tok/s; com 0 tokens na primeira leitura, ela vira a referência e o segundo seguinte mede 40.
        """
        a = self.novo()
        a.registrar(estado_uma_vaga("lendo", 0, 0, id_pedido="x"), 9.0, 9.0)
        a.registrar(estado_uma_vaga("lendo", 0, 0, id_pedido="x"), 10.0, 10.0)
        a.registrar(estado_uma_vaga("gerando", 9000, 0, 4, id_pedido="x"), 11.0, 11.0)
        a.registrar(estado_uma_vaga("gerando", 9000, 0, 44, id_pedido="x"), 12.0, 12.0)
        decode = [p[2] for p in a.retrato()["pedidos"][0]["serie"] if p[2] is not None]
        self.assertEqual(decode, [40.0])
        b = self.novo()
        b.registrar(estado_uma_vaga("lendo", 0, 0, id_pedido="y"), 10.0, 10.0)
        b.registrar(estado_uma_vaga("gerando", 9000, 0, 0, id_pedido="y"), 11.0, 11.0)
        b.registrar(estado_uma_vaga("gerando", 9000, 0, 40, id_pedido="y"), 12.0, 12.0)
        self.assertEqual([p[2] for p in b.retrato()["pedidos"][0]["serie"] if p[2] is not None], [40.0])

    def test_primeira_mudanca_sem_referencia_e_descartada(self):
        """Pedido visto já com tokens gerados: a primeira mudança não vira taxa, a segunda sim."""
        a = self.novo()
        a.registrar(estado_uma_vaga("gerando", 2048, 0, 30), 0.0, 0.0)
        a.registrar(estado_uma_vaga("gerando", 2048, 0, 70), 1.0, 1.0)
        a.registrar(estado_uma_vaga("gerando", 2048, 0, 110), 2.0, 2.0)
        self.assertEqual(a.retrato()["pedidos"][0]["serie"], [[2.0, None, 40.0]])

    def test_sem_contador_nao_inventa_ponto(self):
        """Decode sem `consumidos` nem `tokens_saida` (motor antigo): nenhum ponto, contadores None."""
        a = self.novo()
        for t in (0.0, 1.0, 2.0):
            a.registrar(estado_uma_vaga("gerando"), t, t)
        pedido = a.retrato()["pedidos"][0]
        self.assertEqual((pedido["serie"], pedido["prefill_tokens"], pedido["decode_tokens"]), ([], None, None))

    def test_lote_soma_vagas_e_guarda_o_concluido(self):
        """Duas vagas: total por segundo é a soma; a vaga que some vira concluída com `fim`."""
        a = self.novo()
        a.registrar({"sequencias": [sequencia(0, "gerando", 3000, 0, 0, "a"),
                                    sequencia(1, "lendo", 0, 0, 0, "b")]}, 50.0, 50.0)
        a.registrar({"sequencias": [sequencia(0, "gerando", 3000, 0, 20, "a"),
                                    sequencia(1, "lendo", 2048, 0, 0, "b")]}, 51.0, 51.0)
        a.registrar({"sequencias": [sequencia(1, "gerando", 4096, 0, 0, "b")]}, 52.0, 52.0)
        retrato = a.retrato()
        self.assertEqual(retrato["total"], [[50.0, None, None, 0], [51.0, 2048.0, 20.0, 2], [52.0, 2048.0, None, 1]])
        por_vaga = {p["vaga"]: p for p in retrato["pedidos"]}
        self.assertEqual((por_vaga[0]["ativo"], por_vaga[0]["fim"], por_vaga[1]["ativo"]), (False, 52.0, True))
        self.assertEqual(por_vaga[0]["serie"], [[51.0, None, 20.0]])

    def test_extrair_sem_pedido(self):
        """Ocioso: nada a acompanhar e retrato com listas vazias."""
        self.assertEqual(extrair_sequencias({"estado": "ocioso", "requisicao_atual": None}), [])
        a = self.novo()
        a.registrar({"estado": "ocioso", "requisicao_atual": None}, 0.0, 0.0)
        self.assertEqual(a.retrato(), {"intervalo_s": 1.0, "total": [], "pedidos": []})

    def test_parametros_invalidos(self):
        """Intervalo, janela ou limites não positivos são ValueError."""
        for argumentos in ({"intervalo_s": 0}, {"janela_ticks": 0}, {"pontos_por_pedido": 0}, {"concluidos": -1}):
            with self.subTest(argumentos=argumentos), self.assertRaises(ValueError):
                AmostradorVazao(dict, **argumentos)


class TesteAmostradorComMotorSimulado(unittest.TestCase):
    """Thread do amostrador lendo o motor simulado durante uma geração real (tempo de parede).

    @llmdoc Decode simulado a 40 tok/s com ±15% por token; a média por janela fica longe dos limites usados.
    """

    def test_thread_mede_o_decode_do_motor_simulado(self):
        """Com leitura a cada 0,25 s, o pedido aparece com pontos de decode entre 20 e 80 tok/s e termina concluído.

        @return None
        @llmdoc Os tokens gerados depois da última leitura não entram na contagem do pedido.
        """
        motor = MotorSimulado(taxa_decode=40.0, tokens_resposta=(70, 70), escala_tempo=1.0)
        amostrador = AmostradorVazao(motor.estado, intervalo_s=0.25)
        amostrador.iniciar()
        try:
            fio = threading.Thread(target=lambda: list(motor.gerar({
                "id": "sim1", "mensagens": [{"papel": "user", "conteudo": "oi"}], "max_tokens": 200})))
            fio.start()
            fio.join(timeout=20)
            time.sleep(0.6)
        finally:
            amostrador.parar()
        self.assertFalse(fio.is_alive())
        pedidos = amostrador.retrato()["pedidos"]
        self.assertEqual([(p["id"], p["ativo"]) for p in pedidos], [("sim1", False)])
        decode = [ponto[2] for ponto in pedidos[0]["serie"] if ponto[2] is not None]
        self.assertGreaterEqual(len(decode), 3)
        self.assertTrue(all(20.0 <= v <= 80.0 for v in decode), decode)
        # A última leitura acontece até um intervalo antes do fim: os tokens finais podem ficar fora da contagem.
        self.assertTrue(70 - 0.25 * 80 <= pedidos[0]["decode_tokens"] <= 70, pedidos[0]["decode_tokens"])


if __name__ == "__main__":
    unittest.main()
