"""Testes do reaproveitamento do KV do prefixo do lado do servidor (napkin/server/motor/prefixo_kv.py).

Responsabilidades:
- Conferir o FNV-1a de 64 bits contra os vetores públicos do algoritmo (bytes) e contra a codificação int32
  little-endian dos ids.
- Conferir a guarda, o plano de linhas cortado na guarda (com e sem pedaços, cauda em bloco e em passos M1) e a
  igualdade de partição entre a requisição retomada e a mesma requisição recalculada desde 0.
- Conferir a base que o CachePrefixoSessao devolve (prefixo exato, sobra de um bloco, divergência de ids), o
  registro, a invalidação e o bloco de estado; e o estado do MotorReal sem a troca aberta.
- Conferir que a ArvorePrefixoRadix nunca devolve base igual ao total do prompt: o prompt com total múltiplo exato de
  2048 (a alternância do raciocínio que encurta 4099 para 4096) cai no nó anterior.

@package testes
@llmdoc unittest da biblioteca padrão; nada aqui abre residente, pipe ou GPU.
"""

from __future__ import annotations

import struct
import unittest

from napkin.server.motor.prefixo_kv import (ArvorePrefixoRadix, CachePrefixoSessao, fnv1a64_ids, guarda_prefixo,
                                             linha_retomar, plano_prefill_reaproveitado)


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

    def test_linha_retomar(self):
        """Linha `retomar` com a base e o hash de 16 dígitos dos ids até a base.

        @return None
        @llmdoc Base nula ou acima do prompt é recusada.
        """
        ids = list(range(5000))
        self.assertEqual(linha_retomar(4096, ids), "retomar 4096 %016x" % fnv1a64_ids(ids[:4096]))
        with self.assertRaises(ValueError):
            linha_retomar(0, ids)
        with self.assertRaises(ValueError):
            linha_retomar(6144, ids)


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
        """Pedaço de 8192: linhas até a guarda e a cauda numa linha.

        @return None
        @llmdoc Turno 3 do desenho da prova (30000 tokens) desde 0 e desde 16384.
        """
        self.assertEqual(plano_prefill_reaproveitado(30000, 0, 8192),
                         [(0, 8192), (8192, 8192), (16384, 8192), (24576, 4096), (28672, 1328)])
        self.assertEqual(plano_prefill_reaproveitado(30000, 16384, 8192), [(16384, 8192), (24576, 4096), (28672, 1328)])

    def test_plano_sem_pedacos_corta_na_guarda(self):
        """Linha única (capacidade = prefixo): o corte na guarda separa a cauda.

        @return None
        @llmdoc Sem o corte, a linha única levaria a cauda junto e a partição mudaria entre os braços.
        """
        self.assertEqual(plano_prefill_reaproveitado(8232, 0, 8232), [(0, 8192), (8192, 40)])
        self.assertEqual(plano_prefill_reaproveitado(16684, 8192, 16684), [(8192, 8192), (16384, 300)])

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


class TestCache(unittest.TestCase):
    """Base da próxima requisição, registro e invalidação.

    @llmdoc O cache só vale dentro da troca aberta; aqui não há troca.
    """

    def test_base_e_registro(self):
        """Prefixo exato com sobra de um bloco devolve a guarda; o resto devolve 0.

        @return None
        @llmdoc Inclui ids divergentes dentro do prefixo e prompt que não avança um bloco.
        """
        cache = CachePrefixoSessao()
        s1 = list(range(8232))
        self.assertEqual(cache.consultar(s1), 0)
        cache.registrar(s1, 8192)
        self.assertEqual(cache.posicao, 8192)
        s2 = s1 + list(range(9000, 17452))
        self.assertEqual(cache.consultar(s2), 8192)
        self.assertEqual(cache.consultar(s1 + [7] * 1000), 0)
        divergente = list(s2)
        divergente[100] = 99999
        self.assertEqual(cache.consultar(divergente), 0)
        with self.assertRaises(ValueError):
            cache.registrar(s2, 8192)
        cache.contar_reaproveitamento(8192)
        estado = cache.estado(True, None)
        self.assertEqual((estado["posicao_guardada"], estado["reaproveitamentos"], estado["tokens_reaproveitados"]),
                         (8192, 1, 8192))
        cache.invalidar("fim_troca")
        self.assertEqual((cache.posicao, cache.consultar(s2), cache.invalidacoes), (0, 0, 1))
        self.assertEqual(cache.estado(False, "x")["ultimo_motivo_invalidacao"], "fim_troca")

    def test_sessao_aberta_sem_sobra_minima(self):
        """Na sessão aberta (sobra 0) o turno curto reaproveita; prompt que não passa da guarda não reaproveita.

        @return None
        @llmdoc JUNCAO-KV-SESSAO: o plug abre a requisição com zero blocos NPU quando a guarda nova é a base.
        """
        cache = CachePrefixoSessao()
        s1 = list(range(8232))
        cache.registrar(s1, 8192)
        curto = s1 + list(range(9000, 9800))
        self.assertEqual(cache.consultar(curto), 0)
        self.assertEqual(cache.consultar(curto, 0), 8192)
        self.assertEqual(cache.consultar(s1[:8192], 0), 0)
        self.assertEqual(cache.consultar(s1[:8193], 0), 8192)
        with self.assertRaises(ValueError):
            cache.consultar(curto, -1)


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
        arvore = ArvorePrefixoRadix(max_nos=8)
        arvore.registrar(prompt_fechado[:2048], 2048, fnv1a64_ids(prompt_fechado[:2048]))
        arvore.registrar(prompt_fechado[:4096], 4096, fnv1a64_ids(prompt_fechado[:4096]))
        self.assertEqual(len(prompt_aberto), 4096)
        self.assertEqual(arvore.consultar_melhor(prompt_aberto), (2048, fnv1a64_ids(prompt_aberto[:2048])))
        self.assertEqual(plano_prefill_reaproveitado(len(prompt_aberto), 2048, 8192), [(2048, 2048)])
        self.assertEqual(arvore.consultar_melhor(prompt_fechado[:4096] + [9001])[0], 4096)


if __name__ == "__main__":
    unittest.main()
