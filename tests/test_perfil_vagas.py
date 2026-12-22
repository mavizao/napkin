"""Testes em CPU do seletor de perfil de vagas e contexto e da partida do motor junto com o servidor.

Responsabilidades:
- Listar, por modelo, os perfis que o catálogo público da troca traz (lote e uma vaga, inclusive um perfil de 1 vaga
  com 1.048.576 tokens), em `/v1/models` e `/api/models`, com o perfil ativo marcado e a produção que não cabe na
  memória livre entre os indisponíveis.
- Trocar de perfil pela API com um motor falso: a troca dispara a produção do perfil, reserva a fila (503 nos pedidos),
  só reconcilia quando o perfil vivo muda e recusa perfil desconhecido (400).
- Conferir a recusa por estouro de contexto: 400 em inglês com o limite do perfil ativo e o perfil do mesmo modelo
  que caberia ou, sem nenhum, o de outro modelo (a mesma família primeiro); e a troca para um perfil de 1 vaga de
  outro modelo.
- Conferir a partida do motor: com o `MotorReal` em lote e de uma vaga contra o residente falso, a troca abre na
  partida, o primeiro pedido não abre outra, e a política de ociosidade continua soltando a trava da GPU; no
  servidor, nada sobe sozinho e a partida vem de `POST /api/engine/start` (200 pronta, 503 durante a troca, 500 na
  falha).
- Conferir a reconciliação com o catálogo sem o perfil (a reserva não cai só porque o modelo bate) e a dica no empate
  de contexto e com outro modelo.
- Conferir a regra do contexto acima de 262.144 (só com 1 vaga e até o `max_position_embeddings` dos pesos): a função
  da regra e a troca pedida fora dela recusada com 400.
- Conferir a produção padrão de cada modelo vinda do catálogo (`padroes`): o modelo sem padrão recusa a troca também
  com perfil explícito, a produção fora dos perfis é recusada e o pedido contraditório é 400.

@package testes.test_perfil_vagas
@llmdoc Roda em CPU, sem GPU, residente nem HTTP de produção; reaproveita o residente falso de `test_motor_real` e o
        perfil de lote temporário de `test_lote`.
"""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

import test_lote
import test_motor_real as tmr
from apoio_servidor import ControleFixo, montar_servidor

from llm_http_server.metrics.registry import Registry
from llm_http_server.contract import Capabilities, Engine, InvalidRequest, output_budget
from napkin.server.motor.real import ContextoForaDaRegra, LimiteDosPesosIlegivel, conferir_contexto_do_perfil
from llm_http_server.mock import SimulatedEngine
from napkin.server import catalogo_modelos
from napkin.server.catalogo_modelos import ControladorTrocaModelo
from llm_http_server.core.queue import MultiplexedQueue
from napkin.troca import FORMATO_CATALOGO_PUBLICO

QWEN4 = "Qwen4-35B-A3B"
PADROES_CATALOGO = {"Qwen3.8-Flash-Next": "B41439RMP17", "Qwen3.8-Flash-Next-fast": "B41439RMP17FAST",
                    QWEN4: "QWEN435BA3B", "Qwen4-35B-A3B-fast": "QWEN435BA3BFAST"}
"""Produção padrão de cada modelo no catálogo de `montar_catalogo` (os `padroes` do catálogo público)."""


class _MotorPerfilFalso(Engine):
    """Motor falso de 4 vagas com perfil (vagas e contexto) e recusa por contexto configuráveis.

    @llmdoc `capacidades` acompanha `vagas` e `contexto_max`, que mudam no teste.
    """

    def __init__(self) -> None:
        """Começa no Qwen4 com 4 vagas de 131072.

        @return None
        @llmdoc `vagas` e `contexto_max` mudam no teste para simular o perfil que subiu depois da troca.
        """
        self.vagas = 4
        self.contexto_max = 131072
        self.tokens_prompt = 10

    @property
    def capabilities(self) -> Capabilities:
        """Vagas e contexto do momento.

        @return Capacidades
        @llmdoc Propriedade, porque o teste muda o perfil com o motor vivo.
        """
        return Capabilities(slots=self.vagas, max_context=self.contexto_max)

    def state(self) -> dict:
        """Estado mínimo do contrato com o modelo e o perfil vivos.

        @return dict compatível com `/api/state`.
        @llmdoc O núcleo sobrescreve `vagas` com a capacidade da fila; o perfil do controlador lê `vagas` e
                `contexto_max` do estado da fila, por isso a fila do teste é recriada quando as vagas mudam.
        """
        return {"state": "idle", "queue": 0, "context_used": 0, "max_context": self.contexto_max,
                "model": QWEN4, "model_name": QWEN4, "slots": self.vagas,
                "active_model": {"id": QWEN4, "name": QWEN4, "gdn_mxfp4_mode": 0}, "current_request": None}

    def check_request(self, pedido: dict) -> None:
        """Confere o contexto como o motor real, com o prompt fixo de `tokens_prompt`.

        @param pedido pedido do contrato.
        @return None quando cabe.
        @throws InvalidRequest estouro de contexto (`output_budget`).
        @llmdoc Mesma função de recusa dos motores reais.
        """
        output_budget(self.tokens_prompt, pedido.get("max_tokens"), self.capabilities)

    def generate(self, pedido: dict):
        """Gera um texto curto.

        @param pedido pedido do contrato.
        @return Iterator[dict] eventos do contrato.
        @llmdoc Só para o caminho feliz do 200.
        """
        yield {"type": "start", "id": pedido.get("id"), "prompt_tokens": self.tokens_prompt,
               "reused_tokens": 0}
        yield {"type": "text", "delta": "ok"}
        yield {"type": "end", "reason": "end_turn", "output_tokens": 1, "metrics": {}}

    def count_tokens(self, pedido: dict) -> int:
        """Contagem fixa.

        @param pedido pedido do contrato (não usado).
        @return int `tokens_prompt`.
        @llmdoc Auxiliar.
        """
        return self.tokens_prompt


def _gravar_json(caminho: Path, dados: dict) -> str:
    """Grava um JSON e devolve o caminho como texto.

    @param caminho destino. @param dados conteúdo.
    @return str caminho.
    @llmdoc Auxiliar dos catálogos temporários.
    """
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    return str(caminho)


CONFIG_POR_FAMILIA = {
    "flash": {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"],
              "text_config": {"max_position_embeddings": 262144}},
    "qwen4": {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
              "text_config": {"max_position_embeddings": 1048576}},
}
"""`config.json` mínimo de cada família: o que `identificar_modelo_ativo` usa para o ID do modelo e o
`text_config.max_position_embeddings` dos pesos reais (262.144 no Flash-Next, 1.048.576 no Qwen4), que a regra do
contexto acima de 262.144 lê (`conferir_contexto_do_perfil`)."""


def pasta_pesos(pasta: Path, familia: str) -> str:
    """Pasta de pesos falsa com o `config.json` da família, para o modelo de uma configuração sair dos arquivos.

    @param pasta pasta temporária. @param familia `flash` (Qwen3.8-Flash-Next) ou `qwen4` (Qwen4-35B-A3B).
    @return str caminho da pasta.
    @llmdoc Idempotente: a mesma pasta serve a várias configurações.
    """
    destino = pasta / f"pesos-{familia}"
    destino.mkdir(exist_ok=True)
    _gravar_json(destino / "config.json", CONFIG_POR_FAMILIA[familia])
    return str(destino)


def producao_publica(modelo: str, vagas: int, contexto: int, codigo: str, cabe: bool | None = None,
                     motivo: str | None = None) -> dict:
    """Entrada de uma produção no catálogo público da troca, como o `napkin serve` grava.

    @param modelo ID público do modelo (MODELOS_CATALOGO), que dá a `familia` e o `modo`.
    @param vagas N do perfil. @param contexto T por vaga. @param codigo código da produção (nome da pasta da DLL).
    @param cabe False para a produção que não cabe na memória livre; None para a de modelo não carregado.
    @param motivo motivo de não caber.
    @return dict com `familia`, `modo`, `vagas`, `contexto`, `motor_dll`, `cabe` e `motivo`.
    @llmdoc Cada produção tem a sua DLL (`C:\\napkin\\motor\\<codigo>\\mk395_motor.dll`), para a reconciliação pela
            DLL distinguir as produções.
    """
    entrada = next(m for m in catalogo_modelos.MODELOS_CATALOGO if m["id"] == modelo)
    return {"familia": entrada["family"], "modo": "fast" if entrada["gdn_mxfp4_mode"] else "normal",
            "vagas": vagas, "contexto": contexto, "motor_dll": f"C:\\napkin\\motor\\{codigo}\\mk395_motor.dll",
            "cabe": cabe, "motivo": motivo}


def catalogo_publico(producoes: dict[str, tuple], padroes: dict[str, str]) -> dict:
    """Conteúdo de um catálogo público da troca.

    @param producoes `{codigo: (modelo, vagas, contexto)}` ou `{codigo: (modelo, vagas, contexto, cabe, motivo)}`.
    @param padroes `{id do modelo: codigo}` da produção padrão de cada modelo.
    @return dict no formato FORMATO_CATALOGO_PUBLICO, com os `padroes` na chave `<familia>:<modo>`.
    @llmdoc Auxiliar dos catálogos temporários.
    """
    entradas = {codigo: producao_publica(*dados[:3], codigo, *dados[3:]) for codigo, dados in producoes.items()}
    chaves = {}
    for modelo, codigo in padroes.items():
        entrada = next(m for m in catalogo_modelos.MODELOS_CATALOGO if m["id"] == modelo)
        chaves[f"{entrada['family']}:{'fast' if entrada['gdn_mxfp4_mode'] else 'normal'}"] = codigo
    return {"formato": FORMATO_CATALOGO_PUBLICO, "producoes": entradas, "padroes": chaves}


PRODUCOES_CATALOGO = {
    "B41439RMP17": ("Qwen3.8-Flash-Next", 4, 65536),
    "B41439RMP17B1": ("Qwen3.8-Flash-Next", 1, 262144),
    "B41439RMP17FAST": ("Qwen3.8-Flash-Next-fast", 4, 65536),
    "QWEN435BA3B": (QWEN4, 4, 131072),
    "QWEN435BA3BFAST": ("Qwen4-35B-A3B-fast", 4, 131072),
    "QWEN435BA3B2": (QWEN4, 2, 262144),
    "QWEN435BA3B1M": (QWEN4, 1, 1048576),
    "QWEN435BA3BSEM": (QWEN4, 4, 65536, False, "does not fit the free memory (test)"),
}
"""Produções do catálogo de `montar_catalogo`: modelo, vagas e contexto (e, na que não cabe, `cabe` e o motivo)."""


def montar_catalogo(pasta: Path, producoes: dict[str, tuple] | None = None,
                    padroes: dict[str, str] | None = None) -> Path:
    """Grava um catálogo público da troca com perfis de lote e de uma vaga para o Qwen4 e o Flash-Next.

    @param pasta pasta temporária.
    @param producoes produções a gravar (None = PRODUCOES_CATALOGO).
    @param padroes produção padrão de cada modelo (None = PADROES_CATALOGO).
    @return Path do `catalogo-troca.json`.
    @llmdoc Qwen4: 4×131072 (padrão), 2×262144, 1×1048576 e uma produção que não cabe na memória livre
            (indisponível). Flash-Next: 4×65536 (padrão) e 1×262144. Os `-fast` têm só o perfil padrão.
    """
    caminho = pasta / "catalogo-troca.json"
    _gravar_json(caminho, catalogo_publico(PRODUCOES_CATALOGO if producoes is None else producoes,
                                           PADROES_CATALOGO if padroes is None else padroes))
    return caminho


class TestesPerfisCatalogo(unittest.TestCase):
    """Perfis por modelo, troca de perfil pela API, reserva da fila e recusa por contexto, em servidor real."""

    def setUp(self) -> None:
        """Sobe o servidor em porta efêmera com o motor falso e o catálogo temporário.

        @return None
        @llmdoc O executor da troca só registra a produção pedida.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.pasta = Path(self._pasta.name)
        self.registro = Registry(os.path.join(self._pasta.name, "m.sqlite"))
        self.motor = _MotorPerfilFalso()
        self.trocas: list[str] = []
        self.controlador = ControladorTrocaModelo(
            caminho_catalogo=montar_catalogo(self.pasta), caminho_estado=self.pasta / "troca.json",
            executor=lambda entrada, rotulo, pasta, estado: self.trocas.append(entrada["production"]),
            habilitar_troca=True)
        self.servidor = montar_servidor(self.motor, self.registro, self.controlador)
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
        self.registro.close()
        self._pasta.cleanup()

    def requisitar(self, metodo: str, caminho: str, corpo: dict | None = None, local: bool = False) -> tuple[int, dict]:
        """Chamada HTTP JSON ao servidor do teste.

        @param metodo verbo. @param caminho rota. @param corpo JSON ou None.
        @param local acrescenta o cabeçalho anti-CSRF da troca.
        @return tupla (status, corpo).
        @llmdoc Auxiliar.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.servidor.server_address[1], timeout=10)
        cabecalhos = {"Content-Type": "application/json"} if corpo is not None else {}
        if local:
            cabecalhos["X-Local-Request"] = "1"
        conexao.request(metodo, caminho, body=json.dumps(corpo).encode() if corpo is not None else None,
                        headers=cabecalhos)
        resposta = conexao.getresponse()
        dados = json.loads(resposta.read().decode("utf-8"))
        conexao.close()
        return resposta.status, dados

    def test_lista_perfis_do_catalogo_e_marca_o_ativo(self) -> None:
        """`/api/models`, `/v1/models` e `/api/state` trazem os perfis do disco e o perfil vivo."""
        status, catalogo = self.requisitar("GET", "/api/models")
        self.assertEqual(status, 200)
        self.assertEqual(catalogo["active_profile"]["id"], "4x131072")
        self.assertTrue(catalogo["active_profile"]["cataloged"])
        qwen4 = next(m for m in catalogo["models"] if m["id"] == QWEN4)
        self.assertEqual([p["id"] for p in qwen4["profiles"]], ["4x131072", "2x262144", "1x1048576"])
        self.assertEqual([p["production"] for p in qwen4["profiles"]], ["QWEN435BA3B", "QWEN435BA3B2", "QWEN435BA3B1M"])
        self.assertEqual([p["active"] for p in qwen4["profiles"]], [True, False, False])
        self.assertEqual([p["switchable"] for p in qwen4["profiles"]], [True, True, True])
        self.assertEqual(qwen4["profiles"][2]["label"], "1 slot × 1,048,576 tokens")
        self.assertEqual(qwen4["active_profile"], "4x131072")
        self.assertEqual([i["production"] for i in qwen4["unavailable_profiles"]], ["QWEN435BA3BSEM"])
        flash = next(m for m in catalogo["models"] if m["id"] == "Qwen3.8-Flash-Next")
        self.assertEqual(([p["id"] for p in flash["profiles"]], flash["active_profile"]), (["4x65536", "1x262144"], None))
        self.assertEqual([(p["side"], p["switchable"]) for p in flash["profiles"]], [("publico", True)] * 2)

        status, modelos = self.requisitar("GET", "/v1/models")
        self.assertEqual(status, 200)
        primeiro = modelos["data"][0]
        self.assertEqual((primeiro["id"], primeiro["object"], primeiro["active_profile"]), (QWEN4, "model", "4x131072"))
        self.assertEqual(primeiro["profiles"][1], {"id": "2x262144", "slots": 2, "context": 262144,
                                                 "production": "QWEN435BA3B2", "active": False, "switchable": True,
                                                 "on_trial": False})

        status, estado = self.requisitar("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(estado["active_profile"]["label"], "4 slots × 131,072 tokens")
        self.assertFalse(estado["model_switch"]["in_progress"])
        self.assertIsNone(estado["engine_start"])

    def test_recusa_de_modelo_legado_e_de_modelo_nao_servido_nas_duas_apis(self) -> None:
        """404 nas duas APIs para `mk395` e, sem catálogo da troca, para um modelo que não está carregado."""
        (self.pasta / "catalogo-troca.json").unlink()
        mensagens = [{"role": "user", "content": "oi"}]
        for modelo in ("mk395", "Qwen3.8-Flash-Next"):
            for caminho in ("/v1/chat/completions", "/v1/messages"):
                with self.subTest(modelo=modelo, caminho=caminho):
                    status, erro = self.requisitar("POST", caminho, {"model": modelo, "max_tokens": 10,
                                                                       "messages": mensagens})
                    self.assertEqual(status, 404, erro)
                    self.assertIn(modelo, erro["error"]["message"])
        for caminho in ("/v1/chat/completions", "/v1/messages"):
            status, _ = self.requisitar("POST", caminho, {"model": QWEN4, "max_tokens": 10,
                                                            "messages": mensagens})
            self.assertEqual(status, 200)

    def test_perfil_vivo_fora_do_catalogo_aparece_como_esta(self) -> None:
        """Um perfil que subiu sem estar no catálogo é mostrado, nunca escondido."""
        self.motor.contexto_max = 65536
        _, estado = self.requisitar("GET", "/api/state")
        self.assertEqual((estado["active_profile"]["id"], estado["active_profile"]["cataloged"]), ("4x65536", False))
        self.assertIsNone(estado["active_profile"]["production"])

    def test_troca_de_perfil_pela_API_reserva_a_fila_e_reconcilia_pelo_perfil(self) -> None:
        """Troca de perfil do mesmo modelo: 202, produção do perfil, 503 nos pedidos e conclusão só no perfil novo."""
        status, corpo = self.requisitar("POST", "/api/model/switch", {"model": QWEN4, "profile": "4x131072"},
                                        local=True)
        self.assertEqual((status, corpo["already_active"]), (200, True))

        status, corpo = self.requisitar("POST", "/api/model/switch", {"model": QWEN4, "profile": "3x1"}, local=True)
        self.assertEqual(status, 400)
        self.assertIn("Available profiles: 4x131072 (4 slots × 131,072 tokens), 2x262144", corpo["error"])
        self.assertEqual(self.trocas, [])

        status, corpo = self.requisitar("POST", "/api/model/switch", {"model": QWEN4, "slots": 2}, local=True)
        self.assertEqual(status, 202)
        self.assertEqual((corpo["production"], corpo["profile"], corpo["profile_label"]),
                         ("QWEN435BA3B2", "2x262144", "2 slots × 262,144 tokens"))
        self.assertEqual(self.trocas, ["QWEN435BA3B2"])

        status, erro = self.requisitar("POST", "/v1/chat/completions",
                                       {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual(status, 503)
        self.assertEqual(erro["error"]["code"], "model_switch_in_progress")

        _, troca = self.requisitar("GET", "/api/model/switch")
        self.assertTrue(troca["in_progress"])
        self.assertEqual((troca["model"], troca["profile"]), (QWEN4, "2x262144"))
        _, estado = self.requisitar("GET", "/api/state")
        self.assertTrue(estado["model_switch"]["in_progress"])

        status, _ = self.requisitar("POST", "/api/model/switch", {"model": QWEN4, "profile": "2x262144"},
                                    local=True)
        self.assertEqual(status, 409)

        self.motor.vagas, self.motor.contexto_max = 2, 262144
        fila = self.servidor.engine
        fila.slots = 2
        _, troca = self.requisitar("GET", "/api/model/switch")
        self.assertEqual((troca["in_progress"], troca["phase"]), (False, "done"))
        status, resposta = self.requisitar("POST", "/v1/chat/completions",
                                           {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(resposta["choices"][0]["message"]["content"], "ok")

    def test_troca_por_producao_de_perfil_escolhe_modelo_e_perfil(self) -> None:
        """`{"producao": "QWEN435BA3B2"}` resolve o modelo e o perfil pelo catálogo."""
        status, corpo = self.requisitar("POST", "/api/model/switch", {"production": "QWEN435BA3B2"}, local=True)
        self.assertEqual((status, corpo["model"], corpo["profile"]), (202, QWEN4, "2x262144"))

    def test_recusa_por_estouro_diz_o_limite_e_o_perfil_que_caberia(self) -> None:
        """400 em inglês com o perfil ativo, o tamanho pedido e o perfil do mesmo modelo que cabe."""
        self.motor.tokens_prompt = 140000
        status, erro = self.requisitar("POST", "/v1/chat/completions",
                                       {"model": QWEN4, "max_tokens": 1000,
                                        "messages": [{"role": "user", "content": "longo"}]})
        self.assertEqual(status, 400)
        mensagem = erro["error"]["message"]
        self.assertIn("above the context of 131072 tokens", mensagem)
        self.assertIn("Active profile of Qwen4-35B-A3B: 4 slots × 131,072 tokens per slot; this request needs "
                      "141,000 tokens.", mensagem)
        self.assertIn("The profile 2 slots × 262,144 tokens of the same model fits", mensagem)
        self.assertIn("{\"model\": \"Qwen4-35B-A3B\", \"profile\": \"2x262144\"}", mensagem)

        self.motor.tokens_prompt = 600000
        _, erro = self.requisitar("POST", "/v1/chat/completions",
                                  {"model": QWEN4, "max_tokens": 1000, "messages": [{"role": "user", "content": "x"}]})
        self.assertIn("The profile 1 slot × 1,048,576 tokens of the same model fits: choose it",
                      erro["error"]["message"])

    def test_troca_para_perfil_de_uma_vaga_desta_arvore(self) -> None:
        """O perfil de 1 vaga de outro modelo troca pelo mesmo disparo (202)."""
        status, corpo = self.requisitar("POST", "/api/model/switch",
                                        {"model": "Qwen3.8-Flash-Next", "profile": "1x262144"}, local=True)
        self.assertEqual((status, corpo["production"], corpo["profile_label"]),
                         (202, "B41439RMP17B1", "1 slot × 262,144 tokens"))
        self.assertEqual(self.trocas, ["B41439RMP17B1"])


class TestesRegraContexto(unittest.TestCase):
    """Regra do contexto acima de 262.144: só com 1 vaga e até o `max_position_embeddings` dos pesos."""

    def test_funcao_da_regra(self) -> None:
        """`conferir_contexto_do_perfil`: até 262.144 não lê nada; acima, 1 vaga e o limite dos pesos.

        @return None
        @llmdoc Cobre também o limite no topo do `config.json` (sem `text_config`) e as recusas sem limite legível.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            pesos = pasta_pesos(pasta, "qwen4")
            self.assertIsNone(conferir_contexto_do_perfil(4, 262144, None))
            self.assertIsNone(conferir_contexto_do_perfil(1, 1048576, pesos))
            with self.assertRaises(ContextoForaDaRegra) as recusa:
                conferir_contexto_do_perfil(2, 1048576, pesos)
            self.assertEqual((recusa.exception.vagas, recusa.exception.limite_pesos), (2, None))
            with self.assertRaises(ContextoForaDaRegra) as recusa:
                conferir_contexto_do_perfil(1, 2097152, pesos)
            self.assertEqual(recusa.exception.limite_pesos, 1048576)
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "requires pesos= in the session argv"):
                conferir_contexto_do_perfil(1, 524288, None)
            topo = pasta / "pesos-topo"
            topo.mkdir()
            _gravar_json(topo / "config.json", {"max_position_embeddings": 524288})
            self.assertIsNone(conferir_contexto_do_perfil(1, 524288, str(topo)))
            with self.assertRaises(ContextoForaDaRegra):
                conferir_contexto_do_perfil(1, 524289, str(topo))
            sem_limite = pasta / "pesos-sem-limite"
            sem_limite.mkdir()
            _gravar_json(sem_limite / "config.json", {"text_config": {}})
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "without a positive integer max_position_embeddings"):
                conferir_contexto_do_perfil(1, 524288, str(sem_limite))
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "weights config.json unreadable") as recusa:
                conferir_contexto_do_perfil(1, 524288, str(pasta / "inexistente"))
            self.assertIsInstance(recusa.exception.__cause__, OSError)

    def test_troca_recusa_perfil_fora_da_regra(self) -> None:
        """A troca pedida com mais de uma vaga acima de 262.144 é 400, com a regra dita, e a fila fica livre.

        @return None
        @llmdoc A recusa vem de `_resolver_destino`, antes da busca nos perfis do modelo.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta),
                                                 caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            fila = MultiplexedQueue(_MotorPerfilFalso(), test_lote.RegistroMemoria())
            controlador.bind(fila)
            for corpo in ({"model": QWEN4, "profile": "2x1048576"}, {"model": QWEN4, "slots": 4, "context": 524288}):
                with self.assertRaises(catalogo_modelos.ModelSwitchError) as recusa:
                    controlador.request_switch(corpo)
                self.assertEqual(recusa.exception.status, 400)
                self.assertIn("contexts above 262,144 tokens per slot are served only with 1 slot",
                              recusa.exception.message)
            self.assertTrue(fila.reserve_switch())


class TestesProducaoPadraoDoCatalogo(unittest.TestCase):
    """A produção padrão de cada modelo sai dos `padroes` do catálogo público, nunca do código.

    @llmdoc Modelo sem padrão recusa a troca (400) também com perfil explícito; a produção do catálogo fora dos perfis
            (a que não cabe na memória livre) é recusada com 400; o pedido contraditório é 400.
    """

    def setUp(self) -> None:
        """Pasta temporária do catálogo.

        @return None
        @llmdoc O catálogo é gravado por `controlador`, com os padrões pedidos.
        """
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.pasta = Path(self._tmp.name)
        self.trocas: list[str] = []

    def controlador(self, padroes: dict) -> ControladorTrocaModelo:
        """Grava o catálogo com os padrões pedidos e devolve um controlador novo sobre ele.

        @param padroes `{id do modelo: produção}` da produção padrão de cada modelo.
        @return ControladorTrocaModelo com executor que só anota a produção.
        @llmdoc Controlador novo a cada chamada: sem cache de uma leitura anterior.
        """
        caminho = montar_catalogo(self.pasta, padroes=padroes)
        return ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=self.pasta / "troca.json",
                                      executor=lambda entrada, *_resto: self.trocas.append(entrada["production"]),
                                      habilitar_troca=True)

    @staticmethod
    def state(modelo: str, modo: int, contexto: int) -> dict:
        """Estado vivo de um motor de 4 vagas no modelo e modo pedidos.

        @param modelo ID base do modelo. @param modo `gdn_mxfp4_modo`. @param contexto T por vaga.
        @return dict no formato do `state()` da fila.
        @llmdoc O ID público sai do `active_model` com o modo, como no motor real.
        """
        ativo = modelo if modo == 0 else modelo + "-fast"
        modelo_ativo = {"id": ativo, "name": ativo, "gdn_mxfp4_mode": modo}
        return {"state": "idle", "queue": 0, "in_flight": 0, "current_request": None, "slots": 4,
                "max_context": contexto, "model": ativo, "model_name": ativo, "gdn_mxfp4_mode": modo,
                "gdn_mxfp4": modo != 0, "active_model": modelo_ativo}

    def test_modelo_sem_padrao_recusa_troca_com_perfil_explicito(self) -> None:
        """Modelo sem produção padrão recusa (400) também a troca para um perfil dele."""
        padroes = dict(PADROES_CATALOGO)
        del padroes[QWEN4]
        controlador = self.controlador(padroes)
        estado = self.state("Qwen3.8-Flash-Next", 0, 65536)
        controlador.bind(ControleFixo(estado))
        for corpo in ({"model": QWEN4, "profile": "2x262144"}, {"model": QWEN4, "slots": 2},
                      {"production": "QWEN435BA3B2"}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ModelSwitchError) as caso:
                controlador.request_switch(corpo)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_troca_pedida_para_producao_fora_dos_perfis_e_recusada(self) -> None:
        """`{"producao": <a que não cabe na memória livre>}`: 400 explícito, com o modelo dela no ar ou outro."""
        controlador = self.controlador(dict(PADROES_CATALOGO))
        for estado in (self.state(QWEN4, 0, 131072), self.state("Qwen3.8-Flash-Next", 0, 65536)):
            with self.subTest(modelo=estado["model"]), self.assertRaises(catalogo_modelos.ModelSwitchError) as caso:
                controlador.bind(ControleFixo(estado))
                controlador.request_switch({"production": "QWEN435BA3BSEM"})
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_pedido_contraditorio_e_recusado(self) -> None:
        """`producao` com `modelo`, ou com perfil, é 400: uma escolha não descarta a outra em silêncio."""
        controlador = self.controlador(dict(PADROES_CATALOGO))
        estado = self.state("Qwen3.8-Flash-Next", 0, 65536)
        controlador.bind(ControleFixo(estado))
        for corpo in ({"model": QWEN4, "production": "QWEN435BA3B2"},
                      {"production": "QWEN435BA3B2", "profile": "4x131072"},
                      {"production": "QWEN435BA3B2", "slots": 2},
                      {"production": "QWEN435BA3B2", "context": 262144}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ModelSwitchError) as caso:
                controlador.request_switch(corpo)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])


class TestesFilaDica(unittest.TestCase):
    """A fila explica a recusa por contexto também no evento `error` de `generate`."""

    def test_evento_erro_de_contexto_ganha_a_dica(self) -> None:
        """O `erro` com `tokens_necessarios` sai com o texto da dica; sem dica ligada, inalterado."""
        class MotorQueRecusa(Engine):
            capabilities = Capabilities(slots=1, max_context=100)

            def check_request(self, pedido):
                pass

            def count_tokens(self, pedido):
                return 1

            def state(self):
                return {"state": "idle", "max_context": 100, "slots": 1, "model": QWEN4}

            def generate(self, pedido):
                yield InvalidRequest("context_exceeded", "too big", tokens_needed=150).event()

        fila = MultiplexedQueue(MotorQueRecusa(), test_lote.RegistroMemoria())
        self.assertEqual(list(fila.generate({"id": "a"}))[-1]["message"], "too big")
        fila.set_context_hint(lambda estado, tokens: "needs %d of %d" % (tokens, estado["max_context"]))
        self.assertEqual(list(fila.generate({"id": "b"}))[-1]["message"], "too big. needs 150 of 100")


class TestesPartidaMotorReal(unittest.TestCase):
    """Partida do motor com o `MotorReal` contra o residente falso: a troca abre antes do primeiro pedido.

    @llmdoc Reaproveita as funções de preparação de `test_motor_real.TestesMotorReal` sem herdar os testes dela.
    """

    setUp = tmr.TestesMotorReal.setUp
    tearDown = tmr.TestesMotorReal.tearDown
    gravar_registro = tmr.TestesMotorReal.gravar_registro
    criar = tmr.TestesMotorReal.criar
    trava_livre = tmr.TestesMotorReal.trava_livre

    def criar_lote(self, **extra):
        """MotorReal de 2 vagas a 131072 com o residente falso em lote.

        @param extra parâmetros do construtor.
        @return MotorReal
        @llmdoc Mesma montagem de `test_lote.TestesMotorRealLote.criar_lote`.
        """
        self.residente.fechar()
        self.residente = test_lote.ResidenteFalsoLote()
        self.gravar_registro("262144")
        perfis = {"2": test_lote.gravar_perfil(self.pasta, 2, 131072)}
        return self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=2, perfis_vagas=perfis, **extra)

    def test_lote_partida_abre_a_troca_e_o_primeiro_pedido_nao_abre_outra(self) -> None:
        """Partida pela fila: `ready`, uma troca aberta; o pedido seguinte usa a mesma troca."""
        motor = self.criar_lote()
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        self.assertIsNone(fila.state()["engine_start"])
        self.assertEqual(fila.start_engine(), {"phase": "ready"})
        self.assertEqual(fila.state()["engine_start"]["phase"], "ready")
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertEqual(motor.state()["real_engine"]["session"], "ready")
        eventos = list(fila.generate(tmr.pedido("primeiro pedido", id="p1")))
        self.assertEqual(eventos[-1]["type"], "end")
        self.assertEqual(len(self.residente.trocas), 1)

    def test_uma_vaga_partida_abre_a_sessao_e_o_primeiro_pedido_nao_abre_outra(self) -> None:
        """Sessão contínua de uma vaga: a partida abre a troca; o primeiro pedido não abre outra."""
        motor = self.criar()
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.start_engine()["phase"], "ready")
        self.assertEqual(len(self.residente.trocas), 1)
        eventos = list(fila.generate(tmr.pedido("primeiro pedido")))
        self.assertEqual(eventos[-1]["type"], "end")
        self.assertEqual(len(self.residente.trocas), 1)

    def test_reconciliacao_com_o_motor_vivo_de_uma_vaga(self) -> None:
        """Troca para um perfil de 1 vaga: o estado do `MotorReal` de 1 vaga casa com o catálogo e conclui a troca.

        @return None.
        @llmdoc O `MotorReal` de sessão aberta a 262144 (carga de 262144) informa `vagas` 1 e `contexto_max` 262144, o
                mesmo par da produção de 1 vaga do catálogo; com a DLL publicada, o casamento exige o `motor_dll` dela.
                Com o arquivo de estado em andamento para essa produção, a reconciliação conclui e solta a reserva da
                fila.
        """
        self.gravar_registro("262144")
        motor = self.criar(tmr.ARGV_SESSAO_KV_262K)
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        estado_vivo = fila.state()
        self.assertEqual((estado_vivo["slots"], estado_vivo["max_context"]), (1, 262144))
        modelo = catalogo_modelos.id_modelo_ativo(estado_vivo)
        producoes = {codigo: dados for codigo, dados in PRODUCOES_CATALOGO.items() if codigo != "B41439RMP17B1"}
        producoes["PERFILVIVO1"] = (modelo, 1, 262144)
        caminho = montar_catalogo(self.pasta, producoes)
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        ativo_vivo = estado_vivo["active_model"]
        dll_viva = f"{ativo_vivo['dll_dir']}\\{ativo_vivo['dll']}"
        estado_arquivo = self.pasta / "troca.json"
        controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=estado_arquivo,
                                             executor=lambda *argumentos: None, habilitar_troca=True)
        ativo = controlador.active_profile(estado_vivo)
        self.assertEqual((ativo["id"], ativo["cataloged"], ativo["production"]), ("1x262144", False, None),
                         "with the DLL published, a production with another motor_dll is not identified as the live one")
        dados["producoes"]["PERFILVIVO1"]["motor_dll"] = dll_viva
        _gravar_json(caminho, dados)
        controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=estado_arquivo,
                                             executor=lambda *argumentos: None, habilitar_troca=True)
        ativo = controlador.active_profile(estado_vivo)
        self.assertEqual((ativo["id"], ativo["cataloged"], ativo["production"]), ("1x262144", True, "PERFILVIVO1"))
        self.assertTrue(fila.reserve_switch())
        controlador.bind(fila)
        controlador._fila_reservada = True
        _gravar_json(estado_arquivo, {"em_andamento": True, "fase": "subindo_destino", "producao": "PERFILVIVO1",
                                      "rotulo": "chatperfilvivo1-volta",
                                      "atualizado_em": datetime.now(timezone.utc).isoformat()})
        troca = controlador.ler_estado_troca(modelo, ativo["id"], saudavel=True)
        self.assertEqual((troca["in_progress"], troca["phase"], troca["profile"]), (False, "done", "1x262144"))
        self.assertTrue(fila.reserve_switch())

    def test_partida_segue_a_politica_de_ociosidade_e_solta_a_trava(self) -> None:
        """A troca aberta na partida é liberada pela ociosidade: sessão ausente e trava da GPU solta."""
        motor = self.criar_lote(liberar_apos_ocioso_s=0.3)
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.start_engine()["phase"], "ready")
        self.assertFalse(self.trava_livre())
        test_lote.esperar(lambda: motor.state()["real_engine"]["session"] == "absent")
        test_lote.esperar(self.trava_livre)
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)

    def test_partida_cede_a_troca_a_fila_da_GPU(self) -> None:
        """Com uma admissão `--GPU` esperando (sonda com motivo), o vigia fecha a troca da partida e solta a trava."""
        sinais = [None]
        motor = self.criar_lote(liberar_apos_ocioso_s=900.0, intervalo_cessao_s=60.0, sonda_fila=lambda: sinais[-1])
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.start_engine()["phase"], "ready")
        sinais.append("GPU admission wait mark (test)")
        self.assertEqual(motor._ceder_se_preciso(), "GPU admission wait mark (test)")
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        self.assertTrue(self.trava_livre())

    def test_partida_com_a_fila_da_GPU_pedindo_fica_adiada(self) -> None:
        """Bancada pedida pela fila da GPU na partida: fase `deferred`, nenhuma troca e motor sem erro."""
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=lambda: "manual bench request (test)")
        fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
        resultado = fila.start_engine()
        self.assertEqual(resultado["phase"], "deferred")
        self.assertEqual(self.residente.trocas, [])
        self.assertNotEqual(motor.state()["state"], "error")


def _requisitar(servidor, metodo: str, caminho: str, corpo: dict | None = None,
                cabecalhos: dict | None = None) -> tuple[int, dict]:
    """Chamada HTTP JSON a um servidor de teste.

    @param servidor servidor em porta efêmera. @param metodo verbo. @param caminho rota.
    @param corpo JSON ou None. @param cabecalhos cabeçalhos extras.
    @return tupla (status, corpo).
    @llmdoc Auxiliar das rotas de partida.
    """
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=30)
    cab = dict(cabecalhos or {})
    if corpo is not None:
        cab["Content-Type"] = "application/json"
    conexao.request(metodo, caminho, body=json.dumps(corpo).encode() if corpo is not None else None, headers=cab)
    resposta = conexao.getresponse()
    dados = json.loads(resposta.read().decode("utf-8"))
    conexao.close()
    return resposta.status, dados


class TestesRotaPartida(unittest.TestCase):
    """`POST /api/engine/start`: nada sobe sozinho; a partida vem da rota, com as guardas locais."""

    def montar(self, tmp: str, motor):
        """Servidor de teste com o motor dado.

        @param tmp pasta temporária. @param motor motor do contrato.
        @return tupla (servidor, registro, fio do serve_forever).
        @llmdoc Catálogo inexistente e troca desligada: só a partida importa aqui.
        """
        registro = Registry(os.path.join(tmp, "m.sqlite"))
        servidor = montar_servidor(motor, registro, ControladorTrocaModelo(
            caminho_catalogo=Path(tmp) / "nada.json", caminho_estado=Path(tmp) / "troca.json",
            habilitar_troca=False))
        fio = threading.Thread(target=servidor.serve_forever, daemon=True)
        fio.start()
        self.addCleanup(self.encerrar, servidor, registro, fio)
        return servidor

    @staticmethod
    def encerrar(servidor, registro, fio) -> None:
        """Para o servidor do teste.

        @return None
        @llmdoc Auxiliar.
        """
        servidor.shutdown()
        servidor.server_close()
        fio.join(5)
        registro.close()

    def test_sem_chamada_nada_sobe_e_a_rota_inicia(self) -> None:
        """Sem a rota, `partida_motor` fica None; a rota exige as guardas e responde `ready`."""
        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, SimulatedEngine())
            _, estado = _requisitar(servidor, "GET", "/api/state")
            self.assertIsNone(estado["engine_start"])
            status, erro = _requisitar(servidor, "POST", "/api/engine/start", {})
            self.assertEqual(status, 403)
            self.assertIn("X-Local-Request", erro["error"])
            status, corpo = _requisitar(servidor, "POST", "/api/engine/start", {}, {"X-Local-Request": "1"})
            self.assertEqual((status, corpo["engine_start"]["phase"]), (200, "ready"))
            _, estado = _requisitar(servidor, "GET", "/api/state")
            self.assertEqual(estado["engine_start"]["phase"], "ready")

    def test_rota_durante_a_troca_responde_503(self) -> None:
        """Com a fila reservada para uma troca, a partida responde 503 `switch_in_progress`."""
        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, SimulatedEngine())
            self.assertTrue(servidor.engine.reserve_switch())
            status, corpo = _requisitar(servidor, "POST", "/api/engine/start", {}, {"X-Local-Request": "1"})
            self.assertEqual((status, corpo["engine_start"]["phase"]), (503, "switch_in_progress"))

    def test_rota_com_falha_do_motor_responde_500(self) -> None:
        """Abertura que falha é erro real: 500 com a mensagem."""
        class MotorQueFalha(SimulatedEngine):
            def start_engine(self):
                return {"phase": "failed", "error": "engine start: OSError: no resident"}

        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, MotorQueFalha())
            status, corpo = _requisitar(servidor, "POST", "/api/engine/start", {}, {"X-Local-Request": "1"})
            self.assertEqual(status, 500)
            self.assertIn("no resident", corpo["error"])


class TestesReconciliacaoEDica(unittest.TestCase):
    """Reconciliação com o catálogo degradado (A2) e dica no empate de contexto e com outro modelo (A3)."""

    def test_reserva_nao_cai_com_o_catalogo_sem_o_perfil(self) -> None:
        """Troca de perfil pedida: mesmo sem o perfil no catálogo, só o perfil vivo novo conclui a troca."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            motor = _MotorPerfilFalso()
            fila = MultiplexedQueue(motor, test_lote.RegistroMemoria())
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta),
                                                 caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            controlador.bind(fila)
            status, _ = controlador.request_switch({"model": QWEN4, "profile": "2x262144"})
            self.assertEqual(status, 202)
            controlador._cache_perfis = (None, 0.0, {})
            troca = controlador.ler_estado_troca(QWEN4, "4x131072", saudavel=True)
            self.assertTrue(troca["in_progress"])
            self.assertEqual(troca["profile"], "2x262144")
            self.assertFalse(fila.reserve_switch())
            troca = controlador.ler_estado_troca(QWEN4, "2x262144", saudavel=True)
            self.assertEqual((troca["in_progress"], troca["phase"]), (False, "done"))
            self.assertTrue(fila.reserve_switch())

    def test_leitura_vazia_nunca_entra_no_cache(self) -> None:
        """Leitura sem o catálogo: nunca vira cache bom; o `somente_cache` só tenta de novo após VALIDADE_PERFIS_S.

        @return None.
        @llmdoc Dentro do intervalo a chamada só do cache devolve vazio sem ler o disco (o catálogo recém-gravado não
                aparece); recuado o instante da tentativa que falhou, a chamada seguinte lê e acha o catálogo.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = pasta / "catalogo-troca.json"
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 habilitar_troca=False)
            self.assertEqual(controlador.active_profile(_MotorPerfilFalso().state(), somente_cache=True)["cataloged"],
                             False)
            self.assertIsNone(controlador._cache_perfis)
            self.assertIsNotNone(controlador._leitura_vazia)
            montar_catalogo(pasta)
            self.assertFalse(controlador.active_profile(_MotorPerfilFalso().state(), somente_cache=True)["cataloged"])
            instante, vazio = controlador._leitura_vazia
            controlador._leitura_vazia = (instante - catalogo_modelos.VALIDADE_PERFIS_S - 1, vazio)
            self.assertTrue(controlador.active_profile(_MotorPerfilFalso().state(), somente_cache=True)["cataloged"])
            self.assertIsNotNone(controlador._cache_perfis)
            self.assertIsNone(controlador._leitura_vazia)

    def test_dica_aponta_outro_modelo_quando_nenhum_perfil_do_mesmo_cabe(self) -> None:
        """Sem perfil do Qwen4 que caiba, a dica cita o de outro modelo, preferindo a mesma família.

        @return None.
        @llmdoc Sem o 2×262144 e o 1×1048576 do Qwen4, um pedido de 200.000 não cabe em nenhum perfil dele: o
                Flash-Next 1×262144 cabe com contexto menor, mas o Qwen4-fast 1×1048576 é da mesma família e vence. Com
                2.000.000, acima do maior perfil oferecido, nenhum perfil cabe.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            producoes = {codigo: dados for codigo, dados in PRODUCOES_CATALOGO.items()
                         if codigo not in ("QWEN435BA3B2", "QWEN435BA3B1M")}
            producoes["QWEN435BA3BFAST1M"] = ("Qwen4-35B-A3B-fast", 1, 1048576)
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta, producoes),
                                                 caminho_estado=pasta / "troca.json", habilitar_troca=False)
            controlador.catalog(_MotorPerfilFalso().state())
            dica = controlador.context_hint(_MotorPerfilFalso().state(), 200000)
            self.assertIn("Qwen4-35B-A3B has no other profile registered.", dica)
            self.assertIn("The profile 1 slot × 1,048,576 tokens of the model Qwen4-35B-A3B-fast fits", dica)
            self.assertIn("{\"model\": \"Qwen4-35B-A3B-fast\", \"profile\": \"1x1048576\"}", dica)
            dica = controlador.context_hint(_MotorPerfilFalso().state(), 2000000)
            self.assertIn("Qwen4-35B-A3B has no other profile registered.", dica)
            self.assertIn("No registered profile of any other model fits it either", dica)

    def test_dica_no_empate_de_contexto_prefere_mais_vagas_tambem_em_outro_modelo(self) -> None:
        """2×262144 antes de 1×262144, no mesmo modelo e, sem perfil dele que caiba, no outro modelo.

        @return None.
        @llmdoc O Qwen4 ganha um 1×262144 ao lado do 2×262144, e o Qwen4-fast um 2×262144 e um 1×262144; sem os
                perfis grandes do Qwen4, a dica aponta o 2×262144 do Qwen4-fast.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            producoes = dict(PRODUCOES_CATALOGO)
            producoes["QWEN435BA3B1"] = (QWEN4, 1, 262144)
            producoes["QWEN435BA3BFASTB1"] = ("Qwen4-35B-A3B-fast", 1, 262144)
            producoes["QWEN435BA3BFASTB2"] = ("Qwen4-35B-A3B-fast", 2, 262144)
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta, producoes),
                                                 caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            estado = _MotorPerfilFalso().state()
            controlador.catalog(estado)
            dica = controlador.context_hint(estado, 200000)
            self.assertIn("The profile 2 slots × 262,144 tokens of the same model fits", dica)
            self.assertIn("\"profile\": \"2x262144\"", dica)

            for codigo in ("QWEN435BA3B2", "QWEN435BA3B1", "QWEN435BA3B1M"):
                producoes.pop(codigo)
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta, producoes),
                                                 caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            controlador.catalog(estado)
            dica = controlador.context_hint(estado, 200000)
            self.assertIn("The profile 2 slots × 262,144 tokens of the model Qwen4-35B-A3B-fast fits", dica)
            self.assertIn("{\"model\": \"Qwen4-35B-A3B-fast\", \"profile\": \"2x262144\"}", dica)


if __name__ == "__main__":
    unittest.main()
