"""Testes da sonda da fila da GPU (napkin/server/motor/cessao.py), só com pastas temporárias e um `/proc` simulado.

Responsabilidades:
- Conferir os três sinais (pedido manual, admissão com GPU esperando, rodada à frente da fila), a ordem entre eles e
  as regras de PID morto e de PID reaproveitado (processo vivo fora do escopo `mk395-fila-<rótulo>.scope`).
- Conferir os três casos da rodada viva: a rodada à frente que usa o residente direto cede a GPU; a rodada cliente do
  HTTP (marca `mk395-cliente-http.<pid>` não mais velha que o pid-*.txt) não cede; a rodada encadeada que só espera a
  anterior não cede e passa a contar quando a anterior sai.
- Conferir o escape do nome do escopo, a conversão do caminho UNC do WSL, a saída JSON do script chamado pelo
  `wsl.exe` e a falha explícita da sonda no Windows simulado.
- Conferir que só o esgotamento com mais de uma tentativa vira ErroSondaAposRetentativas (com o número de chamadas
  de cada caso) e que fechar o ajudante persistente não trava com a thread leitora presa no `readline`.
- Conferir o modo persistente com ajudantes reais: esgotamento, ajudante recriado depois do prazo vencido, saída
  fora do contrato como ErroSonda simples, processo que não morre abandonado sem fechar o stdout, `fechar()`
  terminal e `fechar()` que interrompe a consulta em curso sem esperar as retentativas.

@package testes
@llmdoc Testes unittest (biblioteca padrão). Nada aqui lê o /tmp real da bancada nem a fila da meta: cada teste usa
        a sua pasta temporária e aponta `cessao.RAIZ_PROC` para um `/proc` simulado, em que `<pid>/cmdline` é um link
        para o cmdline real (o processo vivo é o do próprio teste ou um filho) e `<pid>/cgroup` diz em que escopo do
        systemd o processo está. A rodada encadeada é um filho que dorme com o PID da anterior como último argumento,
        como o `encadear_na_fila.sh` lança o fila_*.sh.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from napkin.server.motor import cessao
from napkin.server.motor.cessao import (ErroSonda, SondaFilaGPU, caminho_no_wsl, escopo_da_fila,
                                         motivo_rodada_gpu_pendente)

PID_MORTO = 4194303
# @llmdoc Popen verdadeiro, guardado antes dos testes que substituem `subprocess.Popen` (o módulo é o mesmo da sonda).
POPEN_REAL = subprocess.Popen


class TestesSondaFila(unittest.TestCase):
    """Sinais da fila da GPU lidos de uma pasta temporária e de um `/proc` simulado.

    @llmdoc `tmp` faz o papel do /tmp do WSL, `fila` o da FILA-META-1900-20261123 e `proc` o do `/proc`.
    """

    def setUp(self):
        """Cria as pastas temporárias e aponta a sonda para o `/proc` simulado.

        @return None
        @llmdoc Pastas limpas no tearDown; RAIZ_PROC restaurada pelo addCleanup.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.tmp = Path(self._pasta.name) / "tmp"
        self.fila = Path(self._pasta.name) / "fila"
        self.proc = Path(self._pasta.name) / "proc"
        for pasta in (self.tmp, self.fila, self.proc):
            pasta.mkdir()
        trocador = mock.patch.object(cessao, "RAIZ_PROC", str(self.proc))
        trocador.start()
        self.addCleanup(trocador.stop)

    def processo(self, pid: int, rotulo: str | None = None) -> None:
        """Põe um processo no `/proc` simulado.

        @param pid PID real: o cmdline simulado é um link para `/proc/<pid>/cmdline` (PID morto = link quebrado).
        @param rotulo rótulo da rodada cujo escopo o processo ocupa; None = processo fora de qualquer escopo da fila.
        @return None
        @llmdoc A linha do cgroup segue o formato do cgroup v2 do WSL (`0::/system.slice/<unidade>`), conferido em
                rodadas vivas reais.
        """
        pasta = self.proc / str(pid)
        pasta.mkdir(exist_ok=True)
        if not (pasta / "cmdline").is_symlink():
            (pasta / "cmdline").symlink_to("/proc/%d/cmdline" % pid)
        unidade = escopo_da_fila(rotulo) if rotulo is not None else "session-1.scope"
        (pasta / "cgroup").write_text("0::/system.slice/%s\n" % unidade, encoding="utf-8")

    def rodada(self, rotulo: str, pid: int) -> Path:
        """Grava o pid-*.txt da rodada e põe o processo no escopo dela.

        @param rotulo rótulo da rodada.
        @param pid PID do processo da rodada.
        @return Path arquivo pid-<rótulo>.txt.
        @llmdoc Como o `lancar.sh`: o processo nasce no escopo e o arquivo é gravado logo depois.
        """
        self.processo(pid, rotulo)
        arquivo = self.fila / ("pid-%s.txt" % rotulo)
        arquivo.write_text("%d\n" % pid, encoding="ascii")
        return arquivo

    def tearDown(self):
        """Apaga as pastas temporárias.

        @return None
        @llmdoc Auxiliar.
        """
        self._pasta.cleanup()

    def motivo(self):
        """Consulta a sonda nas pastas do teste.

        @return str|None motivo.
        @llmdoc Atalho.
        """
        return motivo_rodada_gpu_pendente(self.tmp, self.fila)

    def test_sem_sinal_nada_pede(self):
        """Pastas vazias (e fila inexistente) não pedem a bancada."""
        self.assertIsNone(self.motivo())
        self.assertIsNone(motivo_rodada_gpu_pendente(self.tmp, self.fila / "inexistente"))

    def test_pedido_manual_vence_os_outros(self):
        """O arquivo de pedido manual pede a bancada e aparece primeiro."""
        self.processo(os.getpid())
        (self.tmp / "mk395-pedido-bancada").write_text("recuperação\n", encoding="utf-8")
        (self.tmp / ("mk395-execucao-esperando.%d" % os.getpid())).touch()
        self.assertIn("pedido manual da bancada", self.motivo())

    def test_admissao_esperando_conta_so_com_pid_vivo(self):
        """Marca de espera com PID vivo pede, sem exigir escopo nem mtime; com PID morto ou sufixo não numérico não."""
        self.processo(PID_MORTO)
        (self.tmp / ("mk395-execucao-esperando.%d" % PID_MORTO)).touch()
        (self.tmp / "mk395-execucao-esperando.lixo").touch()
        self.assertIsNone(self.motivo())
        self.processo(os.getpid())
        marca = self.tmp / ("mk395-execucao-esperando.%d" % os.getpid())
        marca.touch()
        os.utime(marca, (1, 1))
        self.assertEqual(self.motivo(), "admissão com GPU esperando as travas (PID %d)" % os.getpid())

    def rodada_encadeada(self, anterior: int) -> subprocess.Popen:
        """Lança um processo que faz o papel do fila_*.sh encadeado: dorme com o PID anterior por último no argv.

        @param anterior PID da rodada anterior, anexado como último argumento.
        @return subprocess.Popen processo vivo, encerrado e recolhido no fim do teste.
        @llmdoc O Popen só volta depois do exec, então o cmdline já é o do filho quando o teste grava o pid-*.txt.
        """
        filho = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)", str(anterior)])
        self.addCleanup(filho.wait)
        self.addCleanup(filho.kill)
        return filho

    def test_rodada_direta_a_frente_cede(self):
        """Rodada viva à frente, no escopo dela e sem marca de cliente, pede a bancada, por mais velho que seja o pid-*.txt."""
        arquivo = self.rodada("PROVA-R1", os.getpid())
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (PROVA-R1, PID %d)" % os.getpid())
        self.assertEqual(SondaFilaGPU(str(self.tmp), str(self.fila))(), self.motivo())
        os.utime(arquivo, (1, 1))
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (PROVA-R1, PID %d)" % os.getpid())

    def test_pid_vivo_sem_o_escopo_da_fila_nao_conta(self):
        """pid-*.txt com PID vivo fora do escopo da rodada (reaproveitado ou de outra rodada) não pede; PID morto também não."""
        arquivo = self.rodada("E17-R1", os.getpid())
        self.processo(os.getpid())
        self.assertIsNone(self.motivo())
        self.processo(os.getpid(), "E17-R0")
        self.assertIsNone(self.motivo())
        self.processo(PID_MORTO, "E17-R1")
        arquivo.write_text("%d\n" % PID_MORTO, encoding="ascii")
        self.assertIsNone(self.motivo())

    def test_rodada_cliente_do_http_nao_cede(self):
        """Com a marca mk395-cliente-http.<pid> válida a rodada não pede; marca de PID morto não esconde nada."""
        self.rodada("E13-R1", os.getpid())
        (self.tmp / ("mk395-cliente-http.%d" % os.getpid())).touch()
        self.assertIsNone(self.motivo())
        (self.tmp / ("mk395-cliente-http.%d" % os.getpid())).unlink()
        (self.tmp / ("mk395-cliente-http.%d" % PID_MORTO)).touch()
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (E13-R1, PID %d)" % os.getpid())

    def test_marca_de_cliente_mais_velha_que_o_pid_nao_vale(self):
        """Marca de cliente gravada antes do pid-*.txt (além da folga) é de rodada anterior com o mesmo PID e não vale."""
        arquivo = self.rodada("E13-R2", os.getpid())
        marca = self.tmp / ("mk395-cliente-http.%d" % os.getpid())
        marca.touch()
        gravado = arquivo.stat().st_mtime
        os.utime(marca, (gravado - cessao.FOLGA_PID_S + 1, gravado - cessao.FOLGA_PID_S + 1))
        self.assertIsNone(self.motivo())
        os.utime(marca, (gravado - 3600, gravado - 3600))
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (E13-R2, PID %d)" % os.getpid())

    def test_rodada_cliente_nao_esconde_admissao_com_GPU(self):
        """A marca de cliente não apaga a admissão com GPU esperando: essa vai segurar a trava e pede a bancada."""
        self.rodada("E05-R1", os.getpid())
        (self.tmp / ("mk395-cliente-http.%d" % os.getpid())).touch()
        self.assertIsNone(self.motivo())
        (self.tmp / ("mk395-execucao-esperando.%d" % os.getpid())).touch()
        self.assertEqual(self.motivo(), "admissão com GPU esperando as travas (PID %d)" % os.getpid())

    def test_rodada_encadeada_so_conta_quando_a_anterior_sai(self):
        """A encadeada atrás de rodada viva não pede, mesmo com a anterior cliente; sem a anterior viva, passa a pedir."""
        filho = self.rodada_encadeada(os.getpid())
        self.rodada("A-CLIENTE", os.getpid())
        self.rodada("B-DIRETA", filho.pid)
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (A-CLIENTE, PID %d)" % os.getpid())
        (self.tmp / ("mk395-cliente-http.%d" % os.getpid())).touch()
        self.assertIsNone(self.motivo())
        shutil.rmtree(self.proc / str(os.getpid()))
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (B-DIRETA, PID %d)" % filho.pid)

    def test_ultimo_argumento_numerico_fora_da_fila_nao_encadeia(self):
        """Último argumento numérico que não é PID de rodada viva da fila não torna a rodada encadeada."""
        filho = self.rodada_encadeada(PID_MORTO)
        self.rodada("C-DIRETA", filho.pid)
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (C-DIRETA, PID %d)" % filho.pid)

    def test_escopo_da_fila_escapa_como_o_systemd(self):
        """O nome do escopo segue o escape do `systemd-escape --mangle` (conferido no systemd 257)."""
        self.assertEqual(escopo_da_fila("E17-PROMOVER-262K-R2"), "mk395-fila-E17-PROMOVER-262K-R2.scope")
        self.assertEqual(escopo_da_fila("r1.x_y:z@w"), "mk395-fila-r1.x_y:z@w.scope")
        self.assertEqual(escopo_da_fila("a b/c"), "mk395-fila-a\\x20b-c.scope")
        self.assertEqual(escopo_da_fila("ação*"), "mk395-fila-a\\xc3\\xa7\\xc3\\xa3o\\x2a.scope")
        self.processo(os.getpid(), "a b")
        (self.fila / "pid-a b.txt").write_text("%d\n" % os.getpid(), encoding="ascii")
        self.assertEqual(self.motivo(), "rodada da fila da GPU à frente (a b, PID %d)" % os.getpid())

    def test_caminho_no_wsl(self):
        """UNC do WSL vira caminho Linux; outro caminho é recusado."""
        self.assertEqual(caminho_no_wsl(r"\\wsl.localhost\Ubuntu\opt\napkin\servidor\a.py"),
                         "/opt/napkin/servidor/a.py")
        self.assertEqual(caminho_no_wsl(r"\\wsl$\Ubuntu\tmp\x"), "/tmp/x")
        for caminho in (r"C:\mk395\a.py", r"\\wsl.localhost\Ubuntu", r"\\outro\Ubuntu\a"):
            with self.assertRaises(ValueError, msg=caminho):
                caminho_no_wsl(caminho)

    def test_script_imprime_json(self):
        """O ponto de entrada do `wsl.exe` imprime uma linha JSON com o motivo."""
        saida = io.StringIO()
        with redirect_stdout(saida):
            self.assertEqual(cessao.principal([str(self.tmp), str(self.fila)]), 0)
        self.assertEqual(json.loads(saida.getvalue()), {"motivo": None})
        (self.tmp / "mk395-pedido-bancada").touch()
        saida = io.StringIO()
        with redirect_stdout(saida):
            cessao.principal([str(self.tmp), str(self.fila)])
        self.assertIn("pedido manual", json.loads(saida.getvalue())["motivo"])

    def test_sonda_no_linux_e_falha_explicita_no_windows(self):
        """No Linux a sonda lê direto; no Windows simulado, falha do wsl.exe vira ErroSonda (nunca None)."""
        sonda = SondaFilaGPU(str(self.tmp), str(self.fila))
        self.assertIsNone(sonda())
        with mock.patch.object(cessao.os, "name", "nt"), \
                mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"), \
                mock.patch.object(cessao.subprocess, "run", side_effect=OSError("wsl.exe ausente")):
            with self.assertRaises(ErroSonda):
                sonda()
        falso = mock.Mock(returncode=0, stdout=b'{"motivo": 3}\n', stderr=b"")
        with mock.patch.object(cessao.os, "name", "nt"), \
                mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"), \
                mock.patch.object(cessao.subprocess, "run", return_value=falso):
            with self.assertRaises(ErroSonda):
                sonda()
        certo = mock.Mock(returncode=0, stdout=b'{"motivo": "rodada"}\n', stderr=b"")
        with mock.patch.object(cessao.os, "name", "nt"), \
                mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"), \
                mock.patch.object(cessao.subprocess, "run", return_value=certo) as chamada:
            self.assertEqual(sonda(), "rodada")
        self.assertEqual(chamada.call_args.args[0][:6], ["wsl.exe", "-e", "python3", "-I", "-B", "/x/cessao.py"])

    def test_esgotamento_marca_retentativas_so_com_mais_de_uma_tentativa(self):
        """Com 3 tentativas o esgotamento é ErroSondaAposRetentativas; código 2 e esgotamento com 1 tentativa não são."""
        erro_transporte = subprocess.TimeoutExpired("wsl.exe", 15.0)
        codigo2 = subprocess.CompletedProcess([], 2, stdout=b"", stderr=b"ErroSonda: /proc ilegivel")
        casos = ((3, erro_transporte, True, 3), (1, erro_transporte, False, 1), (3, codigo2, False, 1))
        for tentativas, efeito, marcado, chamadas in casos:
            sonda = SondaFilaGPU(str(self.tmp), str(self.fila), tentativas=tentativas, espera_entre_tentativas_s=0.0)
            argumentos = {"side_effect": efeito} if isinstance(efeito, Exception) else {"return_value": efeito}
            with mock.patch.object(cessao.os, "name", "nt"), \
                    mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"), \
                    mock.patch.object(cessao.subprocess, "run", **argumentos) as executar:
                with self.assertRaises(ErroSonda) as capturado:
                    sonda()
            self.assertEqual(isinstance(capturado.exception, cessao.ErroSondaAposRetentativas), marcado,
                             (tentativas, efeito))
            self.assertEqual(executar.call_count, chamadas, (tentativas, efeito))

    def ajudantes_falsos(self, roteiros: list[str]):
        """Substituto do `subprocess.Popen` da sonda que sobe, a cada chamada, um Python com o próximo roteiro.

        @param roteiros código Python de cada ajudante, na ordem das chamadas; o último se repete.
        @return tuple (função para `side_effect`, lista dos processos criados).
        @llmdoc O ajudante é um processo real com stdin e stdout em pipe, como o `wsl.exe --servidor-linha`; os
                argumentos que a sonda passa são ignorados. Todo processo criado é morto no fim do teste.
        """
        criados: list[subprocess.Popen] = []

        def criar(_argv, **opcoes):
            """Sobe o próximo ajudante.

            @param _argv argv que a sonda montou (ignorado).
            @param opcoes stdin, stdout e stderr pedidos pela sonda.
            @return subprocess.Popen ajudante real.
            @llmdoc Registra a limpeza do processo no teste.
            """
            roteiro = roteiros[min(len(criados), len(roteiros) - 1)]
            processo = POPEN_REAL([sys.executable, "-I", "-c", roteiro], **opcoes)
            criados.append(processo)
            self.addCleanup(processo.wait)
            self.addCleanup(lambda: processo.poll() is None and processo.kill())
            return processo

        return criar, criados

    def sonda_persistente(self, **opcoes) -> SondaFilaGPU:
        """SondaFilaGPU no modo persistente, com o fechamento registrado no fim do teste.

        @param opcoes parâmetros do construtor além das pastas e do modo.
        @return SondaFilaGPU
        @llmdoc Espera zero entre tentativas, salvo pedido em contrário.
        """
        sonda = SondaFilaGPU(str(self.tmp), str(self.fila), modo="persistente",
                             **{"espera_entre_tentativas_s": 0.0, **opcoes})
        self.addCleanup(sonda.fechar)
        return sonda

    def no_windows(self, criar_ajudante):
        """Contexto do Windows simulado com o Popen da sonda substituído.

        @param criar_ajudante função de `ajudantes_falsos` (ou um Mock).
        @return contextlib.ExitStack já com os três patches aplicados.
        @llmdoc Usado com `with`.
        """
        pilha = contextlib.ExitStack()
        pilha.enter_context(mock.patch.object(cessao.os, "name", "nt"))
        pilha.enter_context(mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"))
        pilha.enter_context(mock.patch.object(cessao.subprocess, "Popen", side_effect=criar_ajudante))
        return pilha

    def test_persistente_esgotamento_vira_apos_retentativas(self):
        """Ajudante que sai sem responder (EOF) nas 3 tentativas: ErroSondaAposRetentativas, 3 ajudantes criados."""
        criar, criados = self.ajudantes_falsos(["pass"])
        sonda = self.sonda_persistente(tentativas=3)
        with self.no_windows(criar):
            with self.assertRaises(cessao.ErroSondaAposRetentativas):
                sonda()
        self.assertEqual((len(criados), sonda.falhas_transitorias), (3, 3))
        self.assertIsNone(sonda._processo_persistente)

    def test_persistente_recria_ajudante_depois_de_prazo_vencido(self):
        """Ajudante mudo estoura o prazo: é morto e o segundo, que responde, dá a resposta na mesma consulta."""
        mudo = "import time; time.sleep(120)"
        responde = "import sys\nfor _ in sys.stdin:\n    print('{\"motivo\": null}', flush=True)"
        criar, criados = self.ajudantes_falsos([mudo, responde])
        sonda = self.sonda_persistente(tentativas=3, prazo_s=0.3)
        with self.no_windows(criar):
            self.assertIsNone(sonda())
        self.assertEqual((len(criados), sonda.falhas_transitorias), (2, 1))
        self.assertIsNotNone(criados[0].poll())
        self.assertIs(sonda._processo_persistente, criados[1])
        self.assertIn("TimeoutExpired", sonda.ultimo_erro_transitorio)

    def test_persistente_saida_fora_do_contrato_e_erro_simples(self):
        """Linha que não é JSON no modo persistente: ErroSonda simples na hora, sem retentativa, ajudante fechado."""
        banner = "import sys, time\nsys.stdin.readline()\nprint('aviso que nao e JSON', flush=True)\ntime.sleep(120)"
        criar, criados = self.ajudantes_falsos([banner])
        sonda = self.sonda_persistente(tentativas=3)
        with self.no_windows(criar):
            with self.assertRaises(ErroSonda) as capturado:
                sonda()
        self.assertNotIsInstance(capturado.exception, cessao.ErroSondaAposRetentativas)
        self.assertIn("fora do contrato", str(capturado.exception))
        self.assertEqual((len(criados), sonda.falhas_transitorias), (1, 0))
        self.assertIsNotNone(criados[0].poll())
        self.assertIsNone(sonda._processo_persistente)

    def test_processo_que_nao_morre_e_abandonado_sem_fechar_stdout(self):
        """Ajudante vivo depois de terminate e kill: stdout fica aberto, falha registrada e a consulta seguinte recria."""
        teimoso = mock.Mock(pid=4242)
        teimoso.wait.side_effect = subprocess.TimeoutExpired("wsl.exe", cessao.PRAZO_ENCERRAR_AJUDANTE_S)
        teimoso.poll.return_value = None
        sonda = self.sonda_persistente()
        sonda._processo_persistente = teimoso
        with sonda._trava:
            sonda._fechar_sem_trava()
        teimoso.stdin.close.assert_called_once_with()
        teimoso.kill.assert_called_once_with()
        teimoso.stdout.close.assert_not_called()
        self.assertEqual(sonda.ajudantes_abandonados, 1)
        self.assertIn("4242", sonda.ultimo_abandono)
        self.assertIsNone(sonda._processo_persistente)
        criar, criados = self.ajudantes_falsos(["import sys\nfor _ in sys.stdin:\n    print('{\"motivo\": \"r\"}', flush=True)"])
        with self.no_windows(criar):
            self.assertEqual(sonda(), "r")
        self.assertEqual(len(criados), 1)

    def test_consulta_depois_de_fechar_e_recusada_sem_recriar(self):
        """fechar() é terminal nos três caminhos (Linux direto, processo e persistente): ErroSondaFechada, nada sobe."""
        for modo, sistema in (("processo", None), ("processo", "nt"), ("persistente", "nt")):
            sonda = SondaFilaGPU(str(self.tmp), str(self.fila), modo=modo)
            sonda.fechar()
            sonda.fechar()
            with mock.patch.object(cessao.subprocess, "run") as executar, \
                    mock.patch.object(cessao.subprocess, "Popen") as criar, \
                    mock.patch.object(cessao, "caminho_no_wsl", return_value="/x/cessao.py"), \
                    mock.patch.object(cessao.os, "name", sistema or cessao.os.name):
                with self.assertRaises(cessao.ErroSondaFechada):
                    sonda()
            self.assertEqual((executar.call_count, criar.call_count), (0, 0), (modo, sistema))

    def test_fechar_interrompe_consulta_em_curso_sem_esperar_as_retentativas(self):
        """fechar() durante uma consulta presa volta no prazo dele; a consulta sai com ErroSondaFechada e o ajudante morre."""
        criar, criados = self.ajudantes_falsos(["import time; time.sleep(120)"])
        sonda = self.sonda_persistente(tentativas=3, prazo_s=30.0, espera_entre_tentativas_s=10.0)
        erros: list[BaseException] = []

        def consultar():
            """Consulta que fica presa na leitura do ajudante mudo.

            @return None
            @llmdoc Guarda a exceção para o teste conferir.
            """
            try:
                sonda()
            except BaseException as erro:
                erros.append(erro)

        with self.no_windows(criar):
            consulta = threading.Thread(target=consultar, name="teste-consulta-presa", daemon=True)
            consulta.start()
            limite = time.monotonic() + 10.0
            while not criados and time.monotonic() < limite:
                time.sleep(0.01)
            self.assertEqual(len(criados), 1)
            inicio = time.monotonic()
            sonda.fechar()
            self.assertLess(time.monotonic() - inicio, cessao.PRAZO_FECHAR_S)
            consulta.join(timeout=cessao.PRAZO_FECHAR_S)
        self.assertFalse(consulta.is_alive())
        self.assertEqual(len(erros), 1)
        self.assertIsInstance(erros[0], cessao.ErroSondaFechada)
        self.assertEqual(len(criados), 1)
        self.assertIsNotNone(criados[0].poll())
        self.assertIsNone(sonda._processo_persistente)

    def test_fechar_persistente_nao_trava_com_leitura_presa(self):
        """Com a thread leitora presa no readline (prazo vencido), fechar o ajudante mata o processo e volta logo."""
        filho = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.addCleanup(filho.wait)
        self.addCleanup(filho.kill)
        sonda = SondaFilaGPU(str(self.tmp), str(self.fila), prazo_s=0.2, modo="persistente")
        sonda._processo_persistente = filho
        with self.assertRaises(subprocess.TimeoutExpired):
            sonda._ler_linha_com_prazo(filho.stdout)
        fechamento = threading.Thread(target=sonda.fechar, name="teste-fechar-sonda", daemon=True)
        fechamento.start()
        fechamento.join(timeout=10.0)
        self.assertFalse(fechamento.is_alive(), "fechar() travou com o readline preso no stdout")
        self.assertIsNotNone(filho.poll())
        self.assertTrue(filho.stdout.closed)
        self.assertIsNone(sonda._processo_persistente)


if __name__ == "__main__":
    unittest.main()
