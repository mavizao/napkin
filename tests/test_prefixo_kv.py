"""Testes do reaproveitamento do KV do prefixo do lado do servidor (napkin/server/motor/prefixo_kv.py).

Responsabilidades:
- Conferir o FNV-1a de 64 bits contra os vetores públicos do algoritmo (bytes) e contra a codificação int32
  little-endian dos ids.
- Conferir a guarda, o plano de linhas cortado na guarda (com e sem pedaços, cauda em bloco e em passos M1) e a
  igualdade de partição entre a requisição retomada e a mesma requisição recalculada desde 0.
- Conferir que a admissão nunca escolhe um nó Radix com base igual ao total do prompt: o prompt com total múltiplo exato de
  2048 (a alternância do raciocínio que encurta 4099 para 4096) cai no nó anterior.
- Conferir que esquecer um nó recusado pelo HOST não apaga o nó que outra vaga fixou.

@package testes
@llmdoc unittest da biblioteca padrão; nada aqui abre residente, pipe ou GPU.
"""

from __future__ import annotations

import struct
import unittest

from napkin.server.motor.condutor_lote import CondutorLote
from napkin.server.motor.prefixo_kv import (SUBBLOCO_MINIMO, ArvorePrefixoRadix, fnv1a64_ids, guarda_prefixo,
                                             plano_prefill_reaproveitado)


def fnv1a64_bytes(dados: bytes) -> int:
    """FNV-1a de 64 bits de bytes quaisquer, para os vetores públicos.

    @param dados bytes. @return int hash.
    @llmdoc Referência independente da implementação testada (mesma definição do algoritmo).
    """
    h = 0xCBF29CE484222325
    for byte in dados:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class TestFNV(unittest.TestCase):
    """FNV-1a 64 dos ids.

    @llmdoc O HOST (modo_serve.h::fnv1a64_ids) faz a mesma conta sobre os bytes LE de cada int32.
    """

    def test_vetores_publicos(self):
        """Vetores públicos do FNV-1a 64 (string vazia e "a").

        @return None
        @llmdoc Garante a base e o primo.
        """
        self.assertEqual(fnv1a64_bytes(b""), 0xCBF29CE484222325)
        self.assertEqual(fnv1a64_bytes(b"a"), 0xAF63DC4C8601EC8C)

    def test_ids_em_int32_le(self):
        """Os ids entram como int32 little-endian, na ordem.

        @return None
        @llmdoc Inclui id grande do vocabulário e a ordem importa.
        """
        ids = [248046, 198, 5067, 0, 1]
        self.assertEqual(fnv1a64_ids(ids), fnv1a64_bytes(b"".join(struct.pack("<i", t) for t in ids)))
        self.assertNotEqual(fnv1a64_ids([1, 2]), fnv1a64_ids([2, 1]))
        self.assertEqual(fnv1a64_ids([]), 0xCBF29CE484222325)


class TestPlano(unittest.TestCase):
    """Guarda e plano de linhas.

    @llmdoc Mesma regra do HOST (rodar_serve_texto) e do medidor da prova (medir_kvprefixo.linhas_prompt).
    """

    def test_guarda(self):
        """Último múltiplo de 2048.

        @return None
        @llmdoc Abaixo de 2048 não há guarda.
        """
        self.assertEqual(guarda_prefixo(2047), 0)
        self.assertEqual(guarda_prefixo(2048), 2048)
        self.assertEqual(guarda_prefixo(30000), 28672)

    def test_plano_com_pedacos(self):
        """Pedaço de 8192: linhas cheias e a cauda na mesma linha dos últimos blocos cheios.

        @return None
        @llmdoc Turno 3 do desenho da prova (30000 tokens) desde 0 e desde 16384.
        """
        self.assertEqual(plano_prefill_reaproveitado(30000, 0, 8192),
                         [(0, 8192), (8192, 8192), (16384, 8192), (24576, 5424)])
        self.assertEqual(plano_prefill_reaproveitado(30000, 16384, 8192), [(16384, 8192), (24576, 5424)])

    def test_plano_sem_pedacos(self):
        """Linha única (capacidade = prefixo): só a cauda sem lugar para a guarda fina vai separada.

        @return None
        @llmdoc 145 tokens depois do último múltiplo de 2048 é a menor cauda que sempre tem a guarda fina.
        """
        self.assertEqual(plano_prefill_reaproveitado(8232, 0, 8232), [(0, 8192), (8192, 40)])
        self.assertEqual(plano_prefill_reaproveitado(8336, 0, 16384), [(0, 8192), (8192, 144)])
        self.assertEqual(plano_prefill_reaproveitado(8337, 0, 16384), [(0, 8337)])
        self.assertEqual(plano_prefill_reaproveitado(16684, 8192, 16684), [(8192, 8492)])

    def test_cauda_em_passos(self):
        """Cauda abaixo de 16 vai em passos M1.

        @return None
        @llmdoc Mesmo limite do prefixo_grande_texto.
        """
        self.assertEqual(plano_prefill_reaproveitado(4100, 0, 4096), [(0, 4096), (4096, 1), (4097, 1), (4098, 1),
                                                                       (4099, 1)])

    def test_particao_igual_ao_recalculo(self):
        """Linhas da requisição retomada são o final das linhas do recálculo desde 0, com guardas múltiplas do pedaço.

        @return None
        @llmdoc É a propriedade que a prova de bits exige: mesma posição e tamanho de cada linha nos dois braços.
        """
        turnos = (8232, 16684, 30000)
        bases = (0, 8192, 16384)
        for total, base in zip(turnos, bases):
            retomada = plano_prefill_reaproveitado(total, base, 8192)
            recalculo = plano_prefill_reaproveitado(total, 0, 8192)
            self.assertEqual(recalculo[len(recalculo) - len(retomada):], retomada)

    def test_contrato(self):
        """Base fora do múltiplo de 2048, acima da guarda ou capacidade pequena são recusadas.

        @return None
        @llmdoc Recusa explícita, sem plano parcial.
        """
        for total, base, capacidade in ((5000, 1000, 8192), (5000, 6144, 8192), (4096, 4096, 8192), (5000, 0, 1024)):
            with self.assertRaises(ValueError):
                plano_prefill_reaproveitado(total, base, capacidade)


class TestArvoreRadixBorda(unittest.TestCase):
    """Base da árvore radix na borda de 2048.

    @llmdoc Os nós são sempre múltiplos de 2048 (`registrar`), então `total > pos` já deixa ao menos um token novo.
    """

    def test_prompt_multiplo_exato_cai_no_no_anterior(self):
        """Nós em 2048 e 4096: o prompt de 4096 tokens retoma de 2048, o de 4097 retoma de 4096.

        @return None
        @llmdoc Alternância do raciocínio: o turno com o bloco `<think>` fechado tem 4099 tokens e guarda 4096; o
                seguinte, com o raciocínio ligado, tem 4096 e não pode retomar a base 4096.
        """
        base_comum = list(range(100, 100 + 4094))
        prompt_fechado = base_comum + [248046, 198, 248047, 198, 198]
        prompt_aberto = base_comum + [248046, 198]
        arvore = ArvorePrefixoRadix(6)
        arvore.registrar(prompt_fechado[:2048], 2048, fnv1a64_ids(prompt_fechado[:2048]))
        arvore.registrar(prompt_fechado[:4096], 4096, fnv1a64_ids(prompt_fechado[:4096]))
        self.assertEqual(len(prompt_aberto), 4096)

        def base_escolhida(prompt: list[int]) -> tuple:
            """Escolha da admissão com uma vaga livre sem prefixo.

            @param prompt IDs do prompt.
            @return tuple (vaga, base, fnv da base, se veio da árvore).
            """
            return CondutorLote._avaliar_admissao_retrato(prompt, None, [], [(0, [], None, None, 0)],
                                                          arvore.retrato_nos(), (1, SUBBLOCO_MINIMO))[1]

        self.assertEqual(base_escolhida(prompt_aberto), (0, 2048, fnv1a64_ids(prompt_aberto[:2048]), True))
        self.assertEqual(plano_prefill_reaproveitado(len(prompt_aberto), 2048, 8192), [(2048, 2048)])
        self.assertEqual(base_escolhida(prompt_fechado[:4096] + [9001])[1], 4096)

    def test_esquecer_poupa_o_descendente_fixado(self):
        """Esquecer um nó recusado apaga os descendentes soltos e mantém, sem pai, o que outra vaga ainda vai restaurar.

        @return None
        @llmdoc O HOST despeja 1504 e 3008 por falta de páginas e depois guarda 3008 de novo, sem o pai. Uma vaga entra por
                3008 e o fixa; outra é recusada em 1504. O nó fixado existe no HOST: a primeira linha dele tem de achá-lo.
        """
        ids = list(range(100, 100 + 4512))
        nos = [(pos, fnv1a64_ids(ids[:pos])) for pos in (1504, 3008, 4512)]
        for fixado in (1, 2):
            with self.subTest(fixado=nos[fixado][0]):
                arvore = ArvorePrefixoRadix(6)
                for pos, fnv in nos:
                    arvore.registrar(ids[:pos], pos, fnv)
                arvore.fixar(*nos[fixado])
                arvore.esquecer_chave(*nos[0])
                self.assertEqual([arvore.tem(*no) for no in nos], [False, fixado == 1, True])
                arvore.restaurar(*nos[fixado])
                arvore.soltar(*nos[fixado])
                arvore.esquecer_chave(*nos[fixado])
                self.assertEqual(arvore.quantidade_nos, 0)

    def test_no_recusado_e_fixado_deixa_de_ser_oferecido(self):
        """O nó recusado que outra vaga fixou fica até ela o restaurar, mas não é mais oferecido.

        @return None
        @llmdoc Sem isso, a sequência recusada escolheria o mesmo nó de novo.
        """
        ids = list(range(100, 100 + 2048))
        no = (2048, fnv1a64_ids(ids))
        arvore = ArvorePrefixoRadix(6)
        arvore.registrar(ids, *no)
        arvore.fixar(*no)
        arvore.esquecer_chave(*no)
        self.assertEqual((arvore.tem(*no), arvore.retrato_nos()), (False, []))
        arvore.restaurar(*no)
        arvore.soltar(*no)


if __name__ == "__main__":
    unittest.main()
