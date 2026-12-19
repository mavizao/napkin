"""Testes em CPU das guardas da troca ao vivo de modelo e de perfil no `napkin.server`.

Responsabilidades:
- Conferir que a troca, com o modelo, o perfil e a DLL do destino já no ar, só conclui com o motor saudável
  (`motor_saudavel`, o mesmo predicado do `GET /health`) e que `/api/modelo/troca`, `/api/estado` e `/api/modelos`
  mostram a mesma fase (`aguardando_saude`, depois `concluido`), numa troca de perfil do mesmo modelo.
- Conferir que a conclusão é avaliada antes da expiração (uma troca concluída e lenta não aparece como expirada) e que
  o destino em erro expira normalmente.
- Conferir que a troca já dada como concluída não volta a `aguardando_saude` se o motor entrar em erro depois, e que a
  produção de destino sem `motor_dll` não conclui com a DLL viva publicada.
- Conferir o arquivo de estado estragado (JSON inválido, fora de UTF-8, sem objeto, ou troca em andamento sem
  `atualizado_em` válido: fase `erro` com o motivo e a reserva da fila solta) e a falha de leitura do arquivo (exceção
  explícita, reserva mantida).
- Conferir o disparo incerto (prazo do `wsl.exe` estourado: 504, reserva e troca em andamento mantidas) e a falha de
  gravar o estado de erro de um disparo que falhou (o arquivo em andamento é apagado e a mensagem do 500 diz isso).

@package testes.test_guardas_troca_ao_vivo
@llmdoc Roda em CPU, sem GPU, residente nem HTTP de produção; usa o catálogo temporário e o motor falso de perfil de
        `test_perfil_vagas`, com o estado do motor (`estado`) configurável.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import test_lote
import test_perfil_vagas as tpv

from napkin.server.metricas.registro import Registro
from napkin.server.nucleo import catalogo_modelos
from napkin.server.nucleo.catalogo_modelos import ControladorTrocaModelo, motor_saudavel
from napkin.server.nucleo.fila import FilaMultiplexada
from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor
from napkin.server.tradutores import openai as tradutor_openai

QWEN4 = tpv.QWEN4


class _MotorSaudeFalso(tpv._MotorPerfilFalso):
    """Motor falso de perfil com o `estado` do contrato configurável (`ocioso` ou `erro`).

    @llmdoc Só acrescenta a situação ao estado do `_MotorPerfilFalso`.
    """

    def __init__(self) -> None:
        """Começa ocioso, no Qwen4 com 4 vagas de 131072.

        @return None
        @llmdoc `situacao` muda no teste para simular o motor em erro.
        """
        super().__init__()
        self.situacao = "ocioso"

    def estado(self) -> dict:
        """Estado do motor falso de perfil com a situação configurada.

        @return dict compatível com `/api/estado`.
        @llmdoc O núcleo e o catálogo leem `estado` daqui.
        """
        return dict(super().estado(), estado=self.situacao)


def _atrasado(segundos: float) -> str:
    """Instante ISO-8601 em UTC de `segundos` atrás.

    @param segundos atraso em segundos.
    @return str instante para o `atualizado_em` do arquivo de estado.
    @llmdoc Auxiliar da expiração (EXPIRACAO_TROCA_S).
    """
    return (datetime.now(timezone.utc) - timedelta(seconds=segundos)).isoformat()


class TestesSaudeNaReconciliacao(unittest.TestCase):
    """Troca de perfil do mesmo modelo pela API, com o destino no ar e o motor em erro, em servidor real."""

    def setUp(self) -> None:
        """Sobe o servidor em porta efêmera com o motor falso de saúde e o catálogo temporário.

        @return None
        @llmdoc O executor da troca só registra a produção pedida.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.pasta = Path(self._pasta.name)
        self.registro = Registro(os.path.join(self._pasta.name, "m.sqlite"))
        self.rotas = Rotas()
        tradutor_openai.registrar_rotas(self.rotas)
        self.motor = _MotorSaudeFalso()
        self.trocas: list[str] = []
        self.controlador = ControladorTrocaModelo(
            caminho_catalogo=tpv.montar_catalogo(self.pasta), caminho_estado=self.pasta / "troca.json",
            executor=lambda entrada, rotulo, pasta, estado: self.trocas.append(entrada["producao"]),
            habilitar_troca=True)
        self.servidor = criar_servidor("127.0.0.1", 0, self.motor, self.registro, self.rotas, silencioso=True,
                                       controlador_modelos=self.controlador)
        self.fio = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        self.fio.start()

    def tearDown(self) -> None:
        """Para o servidor e limpa a pasta.

        @return None
        @llmdoc Auxiliar.
        """
        self.servidor.shutdown()
        self.servidor.server_close()
        self.fio.join(5)
        self.registro.fechar()
        self._pasta.cleanup()

    def requisitar(self, metodo: str, caminho: str, corpo: dict | None = None, local: bool = False) -> tuple[int, dict]:
        """Chamada HTTP JSON ao servidor do teste.

        @param metodo verbo. @param caminho rota. @param corpo JSON ou None.
        @param local acrescenta o cabeçalho anti-CSRF da troca.
        @return tupla (status, corpo).
        @llmdoc Auxiliar sobre `test_perfil_vagas._requisitar`.
        """
        return tpv._requisitar(self.servidor, metodo, caminho, corpo, {"X-Solicitacao-Local": "1"} if local else None)

    def fases(self) -> list[tuple[bool, str]]:
        """Fase da troca nas três rotas que a mostram.

        @return list `(em_andamento, fase)` de `/api/modelo/troca`, `/api/estado` e `/api/modelos`, nessa ordem.
        @llmdoc As três têm de concordar (`estado_troca_vivo`).
        """
        _, troca = self.requisitar("GET", "/api/modelo/troca")
        _, estado = self.requisitar("GET", "/api/estado")
        _, catalogo = self.requisitar("GET", "/api/modelos")
        return [(item["em_andamento"], item["fase"])
                for item in (troca, estado["troca_modelo"], catalogo["troca"])]

    def test_troca_de_perfil_so_conclui_com_o_motor_saudavel_em_todas_as_rotas(self) -> None:
        """Destino (Qwen4 2×262144) no ar com o motor em erro: `aguardando_saude` nas três rotas, fila reservada."""
        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "vagas": 2}, local=True)
        self.assertEqual((status, corpo["producao"], corpo["perfil"]), (202, "QWEN435BA3B2", "2x262144"))
        self.assertEqual(self.fases(), [(True, "iniciando")] * 3)

        self.motor.situacao = "erro"
        self.motor.vagas, self.motor.contexto_max = 2, 262144
        self.servidor.motor.vagas = 2
        self.assertEqual(self.fases(), [(True, "aguardando_saude")] * 3)
        _, troca = self.requisitar("GET", "/api/modelo/troca")
        self.assertIn("engine is in an error state", troca["erro"])
        status, erro = self.requisitar("POST", "/v1/chat/completions",
                                       {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual((status, erro["error"]["code"]), (503, "model_switch_in_progress"))
        status, _ = self.requisitar("GET", "/health")
        self.assertEqual(status, 503)
        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"}, local=True)
        self.assertEqual(status, 409)
        self.assertIn("already in progress", corpo["erro"])

        self.motor.situacao = "ocioso"
        self.assertEqual(self.fases(), [(False, "concluido")] * 3)
        status, resposta = self.requisitar("POST", "/v1/chat/completions",
                                           {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual((status, resposta["choices"][0]["message"]["content"]), (200, "ok"))
        self.assertEqual(self.requisitar("GET", "/health")[0], 200)
        self.assertEqual(self.trocas, ["QWEN435BA3B2"])

        self.motor.situacao = "erro"
        self.assertEqual(self.fases(), [(False, "concluido")] * 3,
                         "a conclusão vista não volta atrás antes de o roteiro regravar o arquivo")

    def test_saude_nunca_e_presumida(self) -> None:
        """`motor_saudavel` recusa o que não é o dicionário de `estado()`, e `ler_estado_troca` exige a saúde."""
        self.assertTrue(motor_saudavel({"estado": "ocioso"}))
        self.assertFalse(motor_saudavel({"estado": "erro"}))
        with self.assertRaises(TypeError):
            motor_saudavel(None)
        with self.assertRaises(TypeError):
            self.controlador.ler_estado_troca(QWEN4, "4x131072")


class TestesArquivoEExpiracao(unittest.TestCase):
    """Ordem conclusão e expiração, DLL do destino, arquivo de estado estragado ou ilegível, e disparo que falha."""

    def setUp(self) -> None:
        """Monta o catálogo temporário, a fila sobre o motor falso e o controlador.

        @return None
        @llmdoc Sem servidor HTTP: o controlador é chamado direto, com a fila real para a reserva.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.pasta = Path(self._pasta.name)
        self.arquivo = self.pasta / "troca.json"
        self.motor = _MotorSaudeFalso()
        self.fila = FilaMultiplexada(self.motor, test_lote.RegistroMemoria())
        self.executor = lambda *argumentos: None
        self.controlador = ControladorTrocaModelo(caminho_catalogo=tpv.montar_catalogo(self.pasta),
                                                  caminho_estado=self.arquivo,
                                                  executor=lambda *argumentos: self.executor(*argumentos),
                                                  habilitar_troca=True)

    def tearDown(self) -> None:
        """Limpa a pasta.

        @return None
        @llmdoc Auxiliar.
        """
        self._pasta.cleanup()

    def gravar_troca(self, producao: str, atualizado_em: str, rotulo: str = "chatteste-volta") -> None:
        """Grava um arquivo de estado de troca em andamento, como o roteiro.

        @param producao produção de destino. @param atualizado_em instante ISO-8601 da última gravação.
        @param rotulo rótulo da troca (cada troca tem o seu; a conclusão vista é guardada por produção e rótulo).
        @return None
        @llmdoc Auxiliar.
        """
        tpv._gravar_json(self.arquivo, {"em_andamento": True, "fase": "subindo_destino", "producao": producao,
                                        "rotulo": rotulo, "atualizado_em": atualizado_em})

    def test_conclusao_vem_antes_da_expiracao(self) -> None:
        """Troca de mais de EXPIRACAO_TROCA_S: concluída com o destino saudável, expirada com ele em erro ou fora."""
        atraso = catalogo_modelos.EXPIRACAO_TROCA_S + 60
        casos = ((QWEN4, "2x262144", True, "concluido"), (QWEN4, "2x262144", False, "expirado"),
                 (QWEN4, "4x131072", True, "expirado"))
        for indice, (modelo, perfil, saudavel, fase) in enumerate(casos):
            with self.subTest(perfil=perfil, saudavel=saudavel):
                self.gravar_troca("QWEN435BA3B2", _atrasado(atraso), f"chatteste{indice}-volta")
                troca = self.controlador.ler_estado_troca(modelo, perfil, saudavel=saudavel)
                self.assertEqual((troca["em_andamento"], troca["fase"]), (False, fase))

    def test_destino_sem_motor_dll_nao_conclui_com_a_DLL_viva(self) -> None:
        """Motor que publica a DLL e destino sem `motor_dll`: a troca não conclui pela reconciliação."""
        self.gravar_troca("QWEN435BA3B2", _atrasado(1))
        dll_viva = catalogo_modelos.chave_dll("C:\\mk395\\build\\QWEN4-2\\mk395_motor.dll")
        troca = self.controlador.ler_estado_troca(QWEN4, "2x262144", dll_viva, saudavel=True)
        self.assertEqual((troca["em_andamento"], troca["fase"]), (True, "subindo_destino"))
        troca = self.controlador.ler_estado_troca(QWEN4, "2x262144", saudavel=True)
        self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "concluido"))

    def test_arquivo_estragado_sai_como_erro_e_solta_a_reserva(self) -> None:
        """Conteúdo ilegível ou troca sem instante válido: fase `erro` com o motivo e a fila solta."""
        casos = (b"{json_estragado", b"[]", '{"em_andamento": false, "fase": "conclu\u00eddo"}'.encode("cp1252"),
                 b'{"em_andamento": true, "producao": "QWEN435BA3B2"}',
                 b'{"em_andamento": true, "producao": "QWEN435BA3B2", "atualizado_em": "ontem"}')
        for conteudo in casos:
            with self.subTest(conteudo=conteudo):
                status, _ = self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
                self.assertEqual(status, 202)
                self.assertFalse(self.fila.reservar_troca_modelo())
                self.arquivo.write_bytes(conteudo)
                troca = self.controlador.estado_troca_vivo(self.fila.estado(), "4x131072")
                self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "erro"))
                self.assertIn("Unreadable model switch state file", troca["erro"])
                self.assertTrue(self.fila.reservar_troca_modelo())
                self.fila.liberar_troca_modelo()
                self.arquivo.unlink()

    def test_falha_de_leitura_sobe_e_mantem_a_reserva(self) -> None:
        """Erro do sistema ao ler o arquivo: a exceção sobe e a fila continua reservada."""
        status, _ = self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
        self.assertEqual(status, 202)
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("acesso negado")):
            with self.assertRaises(PermissionError):
                self.controlador.estado_troca_vivo(self.fila.estado(), "4x131072")
        self.assertFalse(self.fila.reservar_troca_modelo())

    def test_disparo_incerto_mantem_a_troca_e_a_reserva(self) -> None:
        """Prazo do `wsl.exe` estourado: 504, a fila ainda reservada e o arquivo de estado como estava.

        @return None
        @llmdoc Sem o roteiro, o arquivo segue com o registro `iniciando` do pedido; com o roteiro já tendo gravado o
                fim, vale o fim dele e a reserva cai.
        """
        erro_prazo = subprocess.TimeoutExpired(["wsl.exe"], 15)
        with mock.patch.object(catalogo_modelos.os, "name", "nt"), \
                mock.patch.object(catalogo_modelos.subprocess, "run", side_effect=erro_prazo):
            with self.assertRaises(catalogo_modelos.DisparoTrocaIncerto) as caso:
                catalogo_modelos._disparar_troca_wsl({"producao": "QWEN435BA3B2"}, "chatteste-volta", "/tmp/x",
                                                     self.arquivo)
        self.assertEqual(caso.exception.status, 504)

        def estourar(*_argumentos) -> None:
            raise caso.exception

        self.executor = estourar
        with self.assertRaises(catalogo_modelos.DisparoTrocaIncerto):
            self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
        self.assertFalse(self.fila.reservar_troca_modelo())
        troca = self.controlador.estado_troca_vivo(self.fila.estado(), "4x131072")
        self.assertEqual((troca["em_andamento"], troca["fase"]), (True, "iniciando"))

        def roteiro_ja_terminou(*_argumentos) -> None:
            tpv._gravar_json(self.arquivo, {"em_andamento": False, "fase": "erro", "producao": "QWEN435BA3B2",
                                            "erro": "validacao do roteiro", "atualizado_em": _atrasado(0)})
            raise caso.exception

        self.arquivo.unlink()
        self.executor = roteiro_ja_terminou
        with self.assertRaises(catalogo_modelos.DisparoTrocaIncerto):
            self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
        troca = self.controlador.estado_troca_vivo(self.fila.estado(), "4x131072")
        self.assertEqual((troca["em_andamento"], troca["fase"], troca["erro"]), (False, "erro", "validacao do roteiro"))
        self.assertTrue(self.fila.reservar_troca_modelo())

    def test_falha_ao_gravar_o_erro_do_disparo_apaga_o_estado_em_andamento(self) -> None:
        """Disparo que falha e gravação do erro que falha: 500 com as duas causas, arquivo apagado e fila solta."""
        def falhar(*_argumentos) -> None:
            raise RuntimeError("systemd-run recusou")

        gravar = self.controlador._gravar_estado_troca
        chamadas: list[dict] = []

        def gravar_so_a_primeira(dados: dict) -> None:
            chamadas.append(dict(dados))
            if len(chamadas) > 1:
                raise OSError("disco cheio")
            gravar(dados)

        self.executor = falhar
        with mock.patch.object(self.controlador, "_gravar_estado_troca", side_effect=gravar_so_a_primeira):
            with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
        self.assertEqual(caso.exception.status, 500)
        self.assertIn("systemd-run recusou", caso.exception.mensagem)
        self.assertIn("the error state could not be written (disco cheio), so the in-progress state file was removed",
                      caso.exception.mensagem)
        self.assertTrue(self.fila.reservar_troca_modelo())
        self.fila.liberar_troca_modelo()
        troca = self.controlador.estado_troca_vivo(self.fila.estado(), "4x131072")
        self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "ocioso"))
        with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
            self.controlador.solicitar_troca({"modelo": QWEN4, "vagas": 2}, self.fila)
        self.assertEqual(caso.exception.status, 500, "o executor continua falhando, mas a nova troca não leva 409")


if __name__ == "__main__":
    unittest.main()
