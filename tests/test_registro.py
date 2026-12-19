"""Testes do registro de métricas (`napkin.server.metricas.registro`).

Responsabilidades:
- Conferir o anel de 120 s e os agregados do `instantaneo()`.
- Conferir a gravação em lote, os rollups de 1 min e 1 h, a retenção e o histórico, simulando 30 dias com relógio
  injetável.
- Conferir requisições, razão de tokens, armazenamento, validação de entrada, concorrência e a thread de gravação.

@package testes.test_registro
@llmdoc Testes `unittest` só com a biblioteca padrão; cada teste usa um banco temporário próprio.
"""

import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from napkin.server.metricas.registro import Registro  # noqa: E402

INICIO = 1_800_000_000  # múltiplo de 3600, para baldes previsíveis


class Relogio:
    """Relógio manual para os testes.

    @llmdoc Instância chamável que devolve `agora`; `avancar` move o tempo.
    """

    def __init__(self, inicio: float = INICIO) -> None:
        """Começa no instante dado.

        @param inicio Instante inicial em segundos.
        @return None
        @llmdoc Construtor.
        """
        self.agora = float(inicio)

    def __call__(self) -> float:
        """Devolve o instante atual.

        @return Instante em segundos.
        @llmdoc Contrato de `relogio` do `Registro`.
        """
        return self.agora

    def avancar(self, segundos: float) -> None:
        """Avança o relógio.

        @param segundos Quanto avançar.
        @return None
        @llmdoc Auxiliar dos testes.
        """
        self.agora += segundos


def _requisicao(**campos) -> dict:
    """Monta uma linha de requisição com valores padrão de teste.

    @param campos Campos a sobrescrever.
    @return Linha pronta para `registrar_requisicao`.
    @llmdoc Auxiliar dos testes.
    """
    linha = {"status": 200, "prompt": 1000, "reaproveitado": 800, "saida": 100, "tok_s": 45.0,
             "duracao_ms": 4000.0, "ttft_ms": 500.0, "mtp_aceitacao": 0.7}
    linha.update(campos)
    return linha


class TesteRegistro(unittest.TestCase):
    """Casos do registro de métricas.

    @llmdoc Banco em pasta temporária; `gravacao_automatica=False` salvo no teste da thread.
    """

    def setUp(self) -> None:
        """Cria a pasta temporária e o relógio.

        @return None
        @llmdoc Fixture do unittest.
        """
        self.pasta = tempfile.TemporaryDirectory()
        self.caminho = os.path.join(self.pasta.name, "dados", "metricas.sqlite")
        self.relogio = Relogio()
        self.registros = []

    def tearDown(self) -> None:
        """Fecha os registros abertos e apaga a pasta.

        @return None
        @llmdoc Fixture do unittest.
        """
        for registro in self.registros:
            registro.fechar()
        self.pasta.cleanup()

    def _novo(self, **opcoes) -> Registro:
        """Cria um registro no banco do teste.

        @param opcoes Opções extras do construtor.
        @return O registro.
        @llmdoc Auxiliar; o registro é fechado no `tearDown`.
        """
        opcoes.setdefault("gravacao_automatica", False)
        registro = Registro(self.caminho, relogio=self.relogio, **opcoes)
        self.registros.append(registro)
        return registro

    def _contar(self, tabela: str) -> int:
        """Conta as linhas de uma tabela por uma conexão própria.

        @param tabela Nome da tabela.
        @return Quantidade de linhas.
        @llmdoc Auxiliar de leitura direta do banco.
        """
        with sqlite3.connect(self.caminho) as c:
            return c.execute(f"SELECT COUNT(*) FROM {tabela}").fetchone()[0]

    def test_anel_de_120s_no_instantaneo(self) -> None:
        """O anel guarda só os últimos 120 s e devolve o último valor.

        @return None
        @llmdoc Publica 200 s de amostras e confere o corte.
        """
        r = self._novo()
        for i in range(200):
            r.publicar("decode_tok_s", float(i))
            self.relogio.avancar(1)
        foto = r.instantaneo()
        serie = foto["metricas"]["decode_tok_s"]["serie"]
        self.assertEqual(foto["metricas"]["decode_tok_s"]["ultimo"], 199.0)
        self.assertGreaterEqual(serie[0][0], self.relogio.agora - 120)
        self.assertEqual(len(serie), 120)
        self.relogio.avancar(500)
        self.assertNotIn("decode_tok_s", r.instantaneo()["metricas"])

    def test_gravacao_em_lote_agrega_por_segundo(self) -> None:
        """Várias amostras no mesmo segundo viram um balde com soma, contagem e máximo.

        @return None
        @llmdoc Nada vai ao banco antes de `descarregar()`.
        """
        r = self._novo()
        r.publicar("cpu_pct", 10.0, INICIO + 0.1)
        r.publicar("cpu_pct", 30.0, INICIO + 0.9)
        self.assertEqual(self._contar("amostras_segundo"), 0)
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            linha = c.execute("SELECT t, soma, contagem, maximo FROM amostras_segundo").fetchone()
        self.assertEqual(linha, (INICIO, 40.0, 2.0, 30.0))
        r.publicar("cpu_pct", 50.0, INICIO + 0.5)
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            linha = c.execute("SELECT soma, contagem, maximo FROM amostras_segundo").fetchone()
        self.assertEqual(linha, (90.0, 3.0, 50.0))

    def test_rollups_e_historico_por_janela(self) -> None:
        """Os rollups de 1 min e 1 h fecham e o histórico usa a resolução da janela.

        @return None
        @llmdoc Duas horas de amostras de 1 s com valor igual ao minuto do dia.
        """
        r = self._novo()
        for s in range(2 * 3600):
            r.publicar("gpu_uso_pct", float(s // 60), INICIO + s)
            if s % 300 == 299:
                self.relogio.agora = INICIO + s + 1
                r.descarregar()
        self.relogio.agora = INICIO + 2 * 3600 + 5
        r.descarregar()
        self.assertEqual(self._contar("amostras_minuto"), 120)
        self.assertEqual(self._contar("amostras_hora"), 2)
        h15 = r.historico("15m")["gpu_uso_pct"]
        self.assertEqual(h15[1][0] - h15[0][0], 5)
        self.assertEqual(len(h15), 179)  # janela de 15 min até t+7205, dados até t+7199
        h6 = r.historico("6h")["gpu_uso_pct"]
        self.assertEqual(len(h6), 120)
        self.assertEqual(h6[3], [INICIO + 180, 3.0, 3.0])
        h30 = r.historico("30d")["gpu_uso_pct"]
        self.assertEqual(h30, [[INICIO, sum(range(120)) / 120, 119.0]])
        with self.assertRaises(ValueError):
            r.historico("2h")

    def test_amostra_atrasada_refaz_rollup(self) -> None:
        """Amostra com instante já fechado recalcula o minuto e a hora dela.

        @return None
        @llmdoc Fecha a primeira hora e depois publica um valor alto dentro dela.
        """
        r = self._novo()
        for m in range(61):
            r.publicar("potencia_w", 100.0, INICIO + m * 60)
        self.relogio.agora = INICIO + 3600 + 120
        r.descarregar()
        self.assertEqual(r.historico("30d")["potencia_w"][0][2], 100.0)
        r.publicar("potencia_w", 500.0, INICIO + 30)
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            minuto = c.execute("SELECT soma, contagem, maximo FROM amostras_minuto WHERE t = ?", (INICIO,)).fetchone()
            hora = c.execute("SELECT maximo, contagem FROM amostras_hora WHERE t = ?", (INICIO,)).fetchone()
        self.assertEqual(minuto, (600.0, 2.0, 500.0))
        self.assertEqual(hora, (500.0, 61.0))

    def test_simula_30_dias_com_retencao(self) -> None:
        """Trinta e um dias simulados respeitam 24 h, 7 dias e 30 dias de retenção.

        @return None
        @llmdoc Uma amostra por minuto, descarga a cada hora simulada.
        """
        r = self._novo()
        dias = 31
        for minuto in range(dias * 1440):
            t = INICIO + minuto * 60
            r.publicar("ram_usada_gb", 10.0 + (minuto % 1440) / 1440, t)
            if minuto % 60 == 59:
                self.relogio.agora = t + 60
                r.descarregar()
                if minuto % 1440 == 1439:
                    r.registrar_requisicao(_requisicao(hora=t))
        self.relogio.avancar(5)
        agora = self.relogio.agora
        r._ultima_manutencao = float("-inf")
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            min_seg = c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()[0]
            min_min = c.execute("SELECT MIN(t) FROM amostras_minuto").fetchone()[0]
            min_hora = c.execute("SELECT MIN(t) FROM amostras_hora").fetchone()[0]
        self.assertGreaterEqual(min_seg, agora - 86400)
        self.assertLess(min_seg, agora - 86400 + 120)
        self.assertGreaterEqual(min_min, agora - 7 * 86400)
        self.assertLess(min_min, agora - 7 * 86400 + 120)
        self.assertGreaterEqual(min_hora, agora - 30 * 86400)
        self.assertLess(min_hora, agora - 30 * 86400 + 3600)
        self.assertEqual(self._contar("amostras_segundo"), 1439)  # o corte de 24 h cai 5 s depois de uma amostra
        self.assertEqual(self._contar("amostras_minuto"), 7 * 1440 - 1)  # idem para o corte de 7 dias
        self.assertEqual(self._contar("amostras_hora"), 30 * 24 - 1)  # e para o de 30 dias
        self.assertLessEqual(self._contar("requisicoes"), 31)
        h30 = r.historico("30d")["ram_usada_gb"]
        self.assertEqual(len(h30), 360)
        self.assertGreater(h30[-1][0] - h30[0][0], 29 * 86400)
        self.assertEqual(len(r.historico("7d")["ram_usada_gb"]), 336)
        self.assertEqual(len(r.historico("24h")["ram_usada_gb"]), 288)
        armazenamento = r.armazenamento()
        self.assertGreater(armazenamento["bytes"], 0)
        self.assertEqual(armazenamento["linhas"]["amostras_hora"], 30 * 24 - 1)
        self.assertIsNotNone(armazenamento["crescimento_bytes_dia"])

    def test_retencao_configuravel(self) -> None:
        """Retenção bruta menor apaga as amostras antigas.

        @return None
        @llmdoc Retenção bruta de 10 minutos.
        """
        r = self._novo(retencao_bruta_s=600)
        for s in range(0, 3600, 10):
            r.publicar("fila", 1.0, INICIO + s)
        self.relogio.agora = INICIO + 3605
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            self.assertGreaterEqual(c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()[0], INICIO + 3005)
        self.assertEqual(self._contar("amostras_minuto"), 60)

    def test_requisicoes_junta_pendentes_e_banco(self) -> None:
        """A lista vem da mais nova para a mais antiga, sem duplicar, com extras.

        @return None
        @llmdoc Metade gravada, metade pendente.
        """
        r = self._novo()
        for i in range(5):
            r.registrar_requisicao(_requisicao(saida=i, id=f"req_{i}"))
        r.descarregar()
        for i in range(5, 8):
            r.registrar_requisicao(_requisicao(saida=i, id=f"req_{i}"))
        lista = r.requisicoes(limite=6)
        self.assertEqual([x["saida"] for x in lista], [7, 6, 5, 4, 3, 2])
        self.assertEqual(lista[0]["id"], "req_7")
        self.assertEqual(lista[4]["id"], "req_3")
        self.assertEqual(len(r.requisicoes()), 8)

    def test_razao_tokens_por_periodo(self) -> None:
        """A razão de tokens separa última hora, 24 h e desde a carga.

        @return None
        @llmdoc Carga marcada depois de uma requisição antiga.
        """
        r = self._novo()
        r.registrar_requisicao(_requisicao(hora=INICIO, prompt=100, reaproveitado=0, saida=10))
        r.descarregar()
        self.relogio.agora = INICIO + 7200
        r.marcar_carga()
        r.registrar_requisicao(_requisicao(prompt=1000, reaproveitado=600, saida=50))
        razao = r.razao_tokens()
        self.assertEqual(razao["ultima_hora"], {"gerados": 50, "prefill_novo": 400, "em_cache": 600, "requisicoes": 1})
        self.assertEqual(razao["ultimas_24h"]["gerados"], 60)
        self.assertEqual(razao["ultimas_24h"]["prefill_novo"], 500)
        self.assertEqual(razao["desde_carga"]["requisicoes"], 1)
        self.relogio.agora = INICIO + 2 * 86400
        self.assertEqual(r.razao_tokens()["ultimas_24h"]["requisicoes"], 0)

    def test_agregados_do_painel(self) -> None:
        """P95, requisições por minuto, cache, re-ingestão e MTP sobre as últimas N.

        @return None
        @llmdoc Vinte requisições com duração de 100 a 2000 ms.
        """
        r = self._novo(ultimas_n=20)
        r.registrar_requisicao(_requisicao(hora=INICIO - 3600, duracao_ms=99999.0))
        for i in range(1, 21):
            self.relogio.agora = INICIO + i
            r.registrar_requisicao(_requisicao(
                duracao_ms=100.0 * i, ttft_ms=10.0 * i, prompt=1000, reaproveitado=0 if i <= 5 else 1000,
                mtp_aceitacao=None if i == 1 else 0.5,
            ))
        a = r.instantaneo()["agregados"]
        self.assertEqual(a["amostra"], 20)
        self.assertEqual(a["p95_total_ms"], 1900.0)
        self.assertEqual(a["p95_ttft_ms"], 190.0)
        self.assertEqual(a["requisicoes_por_minuto"], 20)
        self.assertAlmostEqual(a["taxa_reaproveitamento_cache"], 0.75)
        self.assertAlmostEqual(a["taxa_reingestao"], 0.25)
        self.assertAlmostEqual(a["mtp_aceitacao_media"], 0.5)
        r.registrar_requisicao(_requisicao(reaproveitado=0, reingestao=False))
        self.assertAlmostEqual(r.instantaneo()["agregados"]["taxa_reingestao"], 0.2)
        self.relogio.avancar(120)
        self.assertEqual(r.instantaneo()["agregados"]["requisicoes_por_minuto"], 0)

    def test_agregados_vazios_sao_none(self) -> None:
        """Sem requisições, os agregados ficam `None` em vez de zero inventado.

        @return None
        @llmdoc Registro novo.
        """
        a = self._novo().instantaneo()["agregados"]
        self.assertEqual(a["amostra"], 0)
        self.assertIsNone(a["p95_total_ms"])
        self.assertIsNone(a["taxa_reaproveitamento_cache"])
        self.assertEqual(a["requisicoes_por_minuto"], 0)

    def test_reabre_banco_e_recupera_estado(self) -> None:
        """Ao reabrir, os agregados e o ponto dos rollups continuam do banco.

        @return None
        @llmdoc Fecha e reabre o mesmo arquivo.
        """
        r = self._novo()
        r.registrar_requisicao(_requisicao(duracao_ms=1234.0))
        for s in range(180):
            r.publicar("cpu_pct", 5.0, INICIO + s)
        self.relogio.agora = INICIO + 200
        r.fechar()
        self.registros.remove(r)
        r2 = self._novo()
        self.assertEqual(r2.instantaneo()["agregados"]["p95_total_ms"], 1234.0)
        self.assertEqual(r2._minuto_feito, INICIO + 180)
        self.assertEqual(len(r2.requisicoes()), 1)

    def test_validacao_de_entrada(self) -> None:
        """Entradas inválidas falham com exceção explícita.

        @return None
        @llmdoc Sem valor padrão silencioso.
        """
        r = self._novo()
        with self.assertRaises(TypeError):
            r.publicar("cpu_pct", None)
        with self.assertRaises(ValueError):
            r.publicar("cpu_pct", float("nan"))
        with self.assertRaises(ValueError):
            r.publicar("", 1.0)
        with self.assertRaises(KeyError):
            r.registrar_requisicao({"status": 200, "prompt": 1})
        with self.assertRaises(TypeError):
            r.registrar_requisicao(_requisicao(prompt="mil"))
        with self.assertRaises(ValueError):
            r.requisicoes(limite=0)

    def test_concorrencia(self) -> None:
        """Várias threads publicando enquanto outra descarrega não perdem amostras.

        @return None
        @llmdoc Oito produtoras e uma descarregadora.
        """
        r = self._novo()
        self.relogio.agora = INICIO + 10_000

        def produzir(indice: int) -> None:
            """Publica 2000 amostras e algumas requisições.

            @param indice Índice da thread.
            @return None
            @llmdoc Produtora do teste.
            """
            for i in range(2000):
                r.publicar("decode_tok_s", 1.0, INICIO + i)
                if i % 100 == 0:
                    r.registrar_requisicao(_requisicao(saida=indice))

        produtoras = [threading.Thread(target=produzir, args=(k,)) for k in range(8)]
        parar = threading.Event()

        def descarregar() -> None:
            """Descarrega em laço até as produtoras terminarem.

            @return None
            @llmdoc Descarregadora do teste.
            """
            while not parar.is_set():
                r.descarregar()
                r.requisicoes(10)
                r.razao_tokens()

        descarregadora = threading.Thread(target=descarregar)
        descarregadora.start()
        for p in produtoras:
            p.start()
        for p in produtoras:
            p.join()
        parar.set()
        descarregadora.join()
        r.descarregar()
        with sqlite3.connect(self.caminho) as c:
            total = c.execute("SELECT SUM(contagem) FROM amostras_segundo").fetchone()[0]
        self.assertEqual(total, 8 * 2000)
        self.assertEqual(self._contar("requisicoes"), 8 * 20)

    def test_thread_de_gravacao(self) -> None:
        """A thread grava sozinha em lote e `fechar()` descarrega o resto.

        @return None
        @llmdoc Relógio real e intervalo curto.
        """
        r = Registro(self.caminho, intervalo_gravacao_s=0.05)
        r.publicar("cpu_pct", 1.0)
        r.registrar_requisicao(_requisicao())
        limite = time.monotonic() + 5
        while self._contar("requisicoes") == 0 and time.monotonic() < limite:
            time.sleep(0.02)
        self.assertEqual(self._contar("requisicoes"), 1)
        r.publicar("cpu_pct", 2.0)
        r.fechar()
        r.fechar()
        with sqlite3.connect(self.caminho) as c:
            self.assertEqual(c.execute("SELECT SUM(contagem) FROM amostras_segundo").fetchone()[0], 2.0)


if __name__ == "__main__":
    unittest.main()
