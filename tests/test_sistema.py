"""Testes do coletor de sistema (`napkin/server/metricas/sistema.py`).

Responsabilidades:
- conferir o parser do typeperf sobre uma amostra real gravada no 395 em 19/11/2026 (`dados/typeperf_amostra_20261119.csv`,
  5 amostras de 1 s, gravada com `nice -n 19`): cabeçalho, classificação dos adaptadores e valores das métricas
  contra os campos crus lidos à parte pelo módulo `csv`;
- conferir a ausência sem valor inventado (campo vazio, adaptador não classificado) e o leitor do /proc;
- conferir o coletor fora do Windows (publica só CPU e RAM e marca o resto como ausente em `fontes()`);
- conferir o laço do leitor com um typeperf falso (script de shell) que termina sozinho: o motivo registra o término,
  as linhas aceitas e as rejeitadas por número de colunas;
- teste de integração curto (cerca de 6 s, typeperf em prioridade abaixo do normal) que só roda no Windows.

@package testes
@llmdoc Testes unitários (unittest, biblioteca padrão). A integração exige `sys.platform == "win32"` e é pulada no
        WSL; no Windows ela abre o typeperf de verdade e o registrador ADL, se existir.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from napkin.server.metricas import sistema

AMOSTRA = Path(__file__).parent / "dados" / "typeperf_amostra_20261119.csv"
LUID_GPU = "0x00000000_0x00015145"
LUID_NPU = "0x00000000_0x00017237"
# Nomes locais do Windows pt-BR do 395, gravados na amostra (a tradução real vem de traduzir_contadores no Windows).
TRADUCAO_PT = {
    ("Processador", "% tempo de processador"): ("Processor", "% Processor Time"),
    ("Memória", "MBytes disponíveis"): ("Memory", "Available MBytes"),
    ("PhysicalDisk", "Bytes de leitura de disco/s"): ("PhysicalDisk", "Disk Read Bytes/sec"),
    ("PhysicalDisk", "Bytes de gravação de disco/s"): ("PhysicalDisk", "Disk Write Bytes/sec"),
}


def ler_amostra() -> tuple[list[str], list[list[str]]]:
    """Lê a amostra gravada como o leitor faz (página OEM cp850, só linhas CSV).

    @return (cabeçalho, linhas de dados com o mesmo número de campos).
    @llmdoc Auxiliar; a amostra traz também as mensagens finais do typeperf em português, que são descartadas.
    """
    linhas = [l.strip() for l in AMOSTRA.read_bytes().decode("cp850").splitlines()]
    registros = [next(csv.reader([l])) for l in linhas if l.startswith('"')]
    cabecalho = registros[0]
    return cabecalho, [r for r in registros[1:] if len(r) == len(cabecalho)]


class RegistroFalso:
    """Registro mínimo do contrato para os testes.

    @llmdoc Guarda cada publicação em lista.
    """

    def __init__(self):
        """Cria a lista vazia.

        @return None
        @llmdoc Auxiliar.
        """
        self.publicados: list[tuple[str, float, float]] = []

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Guarda a publicação.

        @param nome métrica.
        @param valor valor.
        @param instante instante unix.
        @return None
        @llmdoc Auxiliar.
        """
        self.publicados.append((nome, valor, instante))


class TestParserTypeperf(unittest.TestCase):
    """Parser sobre a amostra real.

    @llmdoc Os valores esperados saem de índices de coluna achados pelo nome no cabeçalho cru.
    """

    @classmethod
    def setUpClass(cls):
        """Lê e interpreta a amostra uma vez.

        @return None
        @llmdoc Auxiliar.
        """
        cls.cabecalho, cls.dados = ler_amostra()
        cls.descritores = sistema.interpretar_cabecalho(cls.cabecalho, TRADUCAO_PT)
        cls.adaptadores = sistema.classificar_adaptadores(cls.descritores)

    def coluna(self, trecho: str) -> int:
        """Índice da única coluna do cabeçalho que contém o trecho.

        @param trecho parte do nome do contador.
        @return índice no registro CSV.
        @llmdoc Falha se houver zero ou mais de uma coluna.
        """
        indices = [i for i, c in enumerate(self.cabecalho) if trecho in c]
        self.assertEqual(len(indices), 1, trecho)
        return indices[0]

    def test_amostra_tem_cinco_linhas_e_todas_as_colunas_reconhecidas(self):
        """A amostra tem 5 linhas de dados e todo contador foi descrito.

        @return None
        @llmdoc Garante que o regex de coluna cobre os nomes reais (máquina, instância com espaço).
        """
        self.assertEqual(len(self.dados), 5)
        self.assertTrue(all(d is not None for d in self.descritores))
        motores = [d for d in self.descritores if d["objeto"] == "GPU Engine"]
        self.assertTrue(all("luid" in d for d in motores))
        objetos = {d["objeto"] for d in self.descritores}
        self.assertTrue({"Processor", "Memory", "PhysicalDisk"} <= objetos)

    def test_sem_traducao_os_nomes_locais_nao_viram_metrica(self):
        """Sem o mapa, as colunas em pt-BR não são confundidas com as inglesas.

        @return None
        @llmdoc Documenta por que a tradução é obrigatória no Windows localizado.
        """
        descritores = sistema.interpretar_cabecalho(self.cabecalho)
        metricas = sistema.interpretar_linha(descritores, self.adaptadores, self.dados[0])
        self.assertNotIn("cpu_pct", metricas)
        self.assertIn("gpu_mem_compartilhada_gb", metricas)

    def test_classifica_gpu_e_npu_pela_topologia(self):
        """GPU = adaptador com 3D, Copy e Compute; NPU = só Compute; o adaptador só 3D fica de fora.

        @return None
        @llmdoc LUIDs do boot em que a amostra foi gravada.
        """
        self.assertEqual(self.adaptadores["gpu"], LUID_GPU)
        self.assertEqual(self.adaptadores["npu"], LUID_NPU)

    def test_valores_batem_com_os_campos_crus(self):
        """CPU, disco, memória de GPU e RAM disponível iguais aos campos crus convertidos.

        @return None
        @llmdoc Confere as unidades: GiB para memória, MB decimal para disco.
        """
        for linha in self.dados:
            metricas = sistema.interpretar_linha(self.descritores, self.adaptadores, linha)
            cpu = linha[self.coluna(r"\Processador(_Total)\% tempo de processador")]
            self.assertAlmostEqual(metricas["cpu_pct"], float(cpu))
            ded = linha[self.coluna(f"GPU Adapter Memory(luid_{LUID_GPU}_phys_0)\\Dedicated Usage")]
            self.assertAlmostEqual(metricas["gpu_mem_dedicada_gb"], float(ded) / 2**30)
            com = linha[self.coluna(f"GPU Adapter Memory(luid_{LUID_GPU}_phys_0)\\Shared Usage")]
            self.assertAlmostEqual(metricas["gpu_mem_compartilhada_gb"], float(com) / 2**30)
            disp = linha[self.coluna("\\Memória\\MBytes disponíveis")]
            self.assertAlmostEqual(metricas["ram_disponivel_gb"], float(disp) / 1024)
            for trecho, nome in (("Bytes de leitura de disco/s", "disco_leitura_mb_s"),
                                 ("Bytes de gravação de disco/s", "disco_escrita_mb_s")):
                bruto = linha[self.coluna(trecho)].strip()
                if bruto:
                    self.assertAlmostEqual(metricas[nome], float(bruto) / 1e6)
                else:
                    self.assertNotIn(nome, metricas)

    def test_uso_e_o_maior_motor_somado_entre_processos(self):
        """gpu_uso_pct = maior motor (eng_N somado entre pids) do LUID da GPU; idem NPU; 3D e Compute à parte.

        @return None
        @llmdoc Conta independente feita sobre o nome cru da coluna, sem o descritor.
        """
        for linha in self.dados:
            metricas = sistema.interpretar_linha(self.descritores, self.adaptadores, linha)
            por_motor: dict = {}
            tres_d = computacao = 0.0
            for c, v in zip(self.cabecalho, linha):
                if "GPU Engine(" not in c or not v.strip():
                    continue
                luid = c.split("_luid_")[1].split("_phys_")[0]
                motor = int(c.split("_eng_")[1].split("_")[0])
                por_motor[(luid, motor)] = por_motor.get((luid, motor), 0.0) + float(v)
                if luid == LUID_GPU and c.endswith("_engtype_3D)\\Utilization Percentage"):
                    tres_d += float(v)
                if luid == LUID_GPU and "_engtype_Compute " in c:
                    computacao += float(v)
            gpu = max(v for (l, _), v in por_motor.items() if l == LUID_GPU)
            npu = max(v for (l, _), v in por_motor.items() if l == LUID_NPU)
            self.assertAlmostEqual(metricas["gpu_uso_pct"], min(gpu, 100.0))
            self.assertAlmostEqual(metricas["npu_uso_pct"], min(npu, 100.0))
            self.assertAlmostEqual(metricas["gpu_uso_3d_pct"], min(tres_d, 100.0))
            self.assertAlmostEqual(metricas["gpu_uso_compute_pct"], min(computacao, 100.0))

    def test_campo_vazio_e_adaptador_ausente_nao_inventam_valor(self):
        """Campo em branco some da saída; sem NPU classificada não sai npu_uso_pct.

        @return None
        @llmdoc O typeperf grava espaço quando o contador não tem valor na amostra.
        """
        linha = list(self.dados[0])
        linha[self.coluna(r"\Processador(_Total)\% tempo de processador")] = " "
        metricas = sistema.interpretar_linha(self.descritores, {"gpu": LUID_GPU, "npu": None}, linha)
        self.assertNotIn("cpu_pct", metricas)
        self.assertNotIn("npu_uso_pct", metricas)
        self.assertIn("gpu_uso_pct", metricas)

    def test_linha_com_colunas_a_menos_falha(self):
        """Linha truncada é erro explícito.

        @return None
        @llmdoc O leitor só chama o parser com o número certo de campos.
        """
        with self.assertRaises(ValueError):
            sistema.interpretar_linha(self.descritores, self.adaptadores, self.dados[0][:-1])

    def test_luid_forcado_prevalece(self):
        """LUID passado por parâmetro substitui a detecção.

        @return None
        @llmdoc Saída de emergência se a topologia mudar com o driver.
        """
        adaptadores = sistema.classificar_adaptadores(self.descritores, luid_gpu="0x00000000_0x00017201")
        self.assertEqual(adaptadores["gpu"], "0x00000000_0x00017201")
        self.assertEqual(adaptadores["npu"], LUID_NPU)

    def test_sem_motores_nao_classifica(self):
        """Cabeçalho sem GPU Engine deixa GPU e NPU ausentes com motivo.

        @return None
        @llmdoc Nunca palpite.
        """
        adaptadores = sistema.classificar_adaptadores([None])
        self.assertIsNone(adaptadores["gpu"])
        self.assertIsNone(adaptadores["npu"])
        self.assertTrue(adaptadores["motivo_gpu"])
        self.assertTrue(adaptadores["motivo_npu"])


class TestLinux(unittest.TestCase):
    """Leitor do /proc e coletor fora do Windows.

    @llmdoc Usa um procfs falso em diretório temporário.
    """

    def test_leitor_proc(self):
        """CPU pelo delta de /proc/stat e RAM por MemTotal − MemAvailable.

        @return None
        @llmdoc A primeira leitura não publica CPU.
        """
        with tempfile.TemporaryDirectory() as raiz:
            Path(raiz, "meminfo").write_text("MemTotal: 8388608 kB\nMemAvailable: 2097152 kB\n", encoding="ascii")
            Path(raiz, "stat").write_text("cpu 100 0 0 900 0 0 0 0 0 0\n", encoding="ascii")
            leitor = sistema.LeitorProcLinux(raiz)
            primeira = leitor.amostrar()
            self.assertNotIn("cpu_pct", primeira)
            self.assertAlmostEqual(primeira["ram_total_gb"], 8.0)
            self.assertAlmostEqual(primeira["ram_usada_gb"], 6.0)
            Path(raiz, "stat").write_text("cpu 175 0 0 925 0 0 0 0 0 0\n", encoding="ascii")
            self.assertAlmostEqual(leitor.amostrar()["cpu_pct"], 75.0)

    @unittest.skipIf(sys.platform == "win32", "caminho fora do Windows")
    def test_coletor_fora_do_windows(self):
        """Publica só CPU e RAM; o resto aparece ausente com motivo em fontes().

        @return None
        @llmdoc Roda o laço real por ~1,2 s com intervalo de 0,2 s.
        """
        registro = RegistroFalso()
        coletor = sistema.ColetorSistema(registro, intervalo_s=0.2)
        coletor.iniciar()
        time.sleep(1.2)
        coletor.parar()
        nomes = {n for n, _, _ in registro.publicados}
        self.assertTrue(nomes <= {"cpu_pct", "ram_total_gb", "ram_usada_gb"})
        self.assertIn("cpu_pct", nomes)
        fontes = coletor.fontes()
        self.assertEqual(set(fontes), set(sistema.METRICAS_SISTEMA))
        self.assertFalse(fontes["gpu_temp_c"]["disponivel"])
        self.assertIn("outside Windows", fontes["gpu_temp_c"]["motivo"])
        self.assertTrue(fontes["ram_total_gb"]["disponivel"])


@unittest.skipIf(sys.platform == "win32", "o typeperf falso é um script de shell")
class TestLeitorTypeperfProcessoFalso(unittest.TestCase):
    """Laço do `LeitorTypeperf` com um executável falso que imprime CSV e termina sozinho.

    @llmdoc Antes da correção, o processo que saía sozinho com código 0 ou 1 não deixava `erro` e era reaberto em
            laço; o painel só via "typeperf sem amostra recente". Agora o motivo diz o que aconteceu.
    """

    def rodar(self, conteudo: bytes) -> sistema.LeitorTypeperf:
        """Roda o leitor com um typeperf falso que imprime `conteudo` e sai com código 0.

        @param conteudo bytes impressos pelo executável falso (página cp850, como o typeperf no 395).
        @return leitor já parado, com `erro`, `linhas_rejeitadas` e `ultima()` preenchidos.
        @throws AssertionError se o leitor não registrar o término em 5 s.
        @llmdoc O script fica num diretório temporário apagado no fim.
        """
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "saida.csv"
            saida.write_bytes(conteudo)
            falso = Path(pasta) / "typeperf_falso.sh"
            falso.write_text(f"#!/bin/sh\ncat '{saida}'\n", encoding="ascii")
            falso.chmod(0o755)
            leitor = sistema.LeitorTypeperf(executavel=str(falso))
            leitor.iniciar()
            try:
                limite = time.monotonic() + 5
                while not leitor.erro and time.monotonic() < limite:
                    time.sleep(0.05)
            finally:
                leitor.parar()
        self.assertTrue(leitor.erro, "o término do typeperf falso não foi registrado")
        return leitor

    def test_termino_sozinho_vira_erro_com_as_linhas_aceitas(self):
        """A amostra real inteira (5 linhas de dados) e o fim do processo: amostra guardada e motivo explícito.

        @return None
        @llmdoc `diagnostico` devolve o erro mesmo com a amostra guardada.
        """
        leitor = self.rodar(AMOSTRA.read_bytes())
        self.assertIsNotNone(leitor.ultima())
        self.assertIn("exited on its own (code 0) after 5 accepted data line(s)", leitor.erro)
        self.assertEqual(leitor.diagnostico(time.time()), leitor.erro)

    def test_linha_com_colunas_a_menos_e_contada(self):
        """Cabeçalho real e uma linha de dados truncada: nenhuma amostra e uma rejeição no motivo.

        @return None
        @llmdoc A linha truncada antes era descartada sem rastro.
        """
        cabecalho = AMOSTRA.read_bytes().splitlines()[0]
        leitor = self.rodar(cabecalho + b'\r\n"12/09/2026 01:00:00.000","1.0","2.0"\r\n')
        self.assertIsNone(leitor.ultima())
        self.assertEqual(leitor.linhas_rejeitadas, 1)
        self.assertIn("0 accepted data line(s); 1 rejected", leitor.erro)


@unittest.skipUnless(sys.platform == "win32", "integração só no Windows")
class TestIntegracaoWindows(unittest.TestCase):
    """Coletor real no Windows, curto.

    @llmdoc Cerca de 6 s; typeperf com prioridade abaixo do normal (padrão do leitor).
    """

    def test_coletor_publica_no_windows(self):
        """Em ~6 s publica CPU, RAM e memória da GPU; temperatura e potência se o registrador ADL existir.

        @return None
        @llmdoc Imprime fontes() e a última amostra para conferência manual.
        """
        registro = RegistroFalso()
        coletor = sistema.ColetorSistema(registro, intervalo_s=1.0)
        inicio = time.monotonic()
        coletor.iniciar()
        try:
            while time.monotonic() - inicio < 6.0:
                time.sleep(0.5)
        finally:
            coletor.parar()
        nomes = {n for n, _, _ in registro.publicados}
        fontes = coletor.fontes()
        for nome, info in sorted(fontes.items()):
            print(nome, info, file=sys.stderr)
        print("ultimos", coletor._ultimos, file=sys.stderr)
        for obrigatoria in ("cpu_pct", "ram_total_gb", "ram_usada_gb", "gpu_mem_compartilhada_gb", "gpu_uso_pct"):
            self.assertIn(obrigatoria, nomes)
        if sistema.REGISTRADOR_ADL.exists():
            self.assertIn("gpu_temp_c", nomes, fontes["gpu_temp_c"]["motivo"])
            self.assertIn("potencia_w", nomes, fontes["potencia_w"]["motivo"])


if __name__ == "__main__":
    unittest.main()
