"""Testes em CPU do seletor de perfil de vagas e contexto e da partida do motor junto com o servidor.

Responsabilidades:
- Listar, por modelo, os perfis que o `producoes.json` traz de fato (lote e uma vaga, inclusive um perfil de 1 vaga
  com 1.048.576 tokens declarado por `"modelo"`), em `/v1/models` e `/api/modelos`, com o perfil ativo marcado.
- Trocar de perfil pela API com um motor falso: a troca dispara a produção do perfil, reserva a fila (503 nos pedidos),
  só reconcilia quando o perfil vivo muda e recusa perfil desconhecido (400) e perfil que o roteiro não troca (501).
- Conferir a recusa por estouro de contexto: 400 em inglês com o limite do perfil ativo e o perfil do mesmo modelo
  que caberia ou, sem nenhum, o de outro modelo (a mesma família primeiro); e a troca para um perfil de 1 vaga desta
  árvore (lado `vagas1`), sem o 501 que fica só para o lado `producao`.
- Conferir a partida do motor: com o `MotorReal` em lote e de uma vaga contra o residente falso, a troca abre na
  partida, o primeiro pedido não abre outra, e a política de ociosidade continua soltando a trava da GPU; no
  servidor, nada sobe sozinho e a partida vem de `POST /api/motor/iniciar` (200 pronta, 503 durante a troca, 500 na
  falha).
- Conferir a reconciliação com o catálogo sem o perfil (a reserva não cai só porque o modelo bate) e a dica que
  prefere um perfil trocável.
- Conferir a regra do contexto acima de 262.144 (só com 1 vaga e até o `max_position_embeddings` dos pesos): a função
  da regra, os perfis fora dela fora do seletor (com o motivo) e a troca pedida fora dela recusada com 400.
- Conferir que a configuração de uma vaga com `perfis_vagas["1"]` (o `-fast` de uma vaga, servido pelo lote) é lida
  pelo perfil de lote: contexto e DLL do perfil, não os do topo.
- Conferir a produção padrão de cada modelo vinda do `producoes.json` (`producao_padrao_por_modelo`): as R102
  promovidas só pela edição do catálogo e reconhecidas no ar, normal e `-fast`, com a produção viva casada também pela
  DLL; e o modelo sem padrão, com padrão fora de `producoes` ou com padrão que serve outro modelo, relatado e recusado
  na troca.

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

from napkin.server.metricas.registro import Registro
from napkin.server.motor.base import PedidoInvalido, orcamento_saida
from napkin.server.motor.real import ContextoForaDaRegra, LimiteDosPesosIlegivel, conferir_contexto_do_perfil
from napkin.server.motor.simulado import MotorSimulado
from napkin.server.nucleo import catalogo_modelos
from napkin.server.nucleo.catalogo_modelos import (CHAVE_PRODUCAO_PADRAO, ControladorTrocaModelo,
                                                     ler_perfil_configuracao)
from napkin.server.nucleo.fila import FilaMultiplexada
from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor
from napkin.server.tradutores import openai as tradutor_openai

QWEN4 = "Qwen4-35B-A3B"
PADROES_CATALOGO = {"Qwen3.8-Flash-Next": "B41439RMP17", "Qwen3.8-Flash-Next-fast": "B41439RMP17FAST",
                    QWEN4: "QWEN435BA3B", "Qwen4-35B-A3B-fast": "QWEN435BA3BFAST"}
"""Produção padrão de cada modelo no catálogo de `montar_catalogo` (chave CHAVE_PRODUCAO_PADRAO)."""


class _MotorPerfilFalso:
    """Motor falso de 4 vagas com perfil (vagas e contexto) e recusa por contexto configuráveis.

    @llmdoc Não é subclasse de `Motor`: sem `iniciar_motor`, a partida sai `not_applicable` e não ocupa a fila.
    """

    capacidade = 4

    def __init__(self) -> None:
        """Começa no Qwen4 com 4 vagas de 131072.

        @return None
        @llmdoc `vagas` e `contexto_max` mudam no teste para simular o perfil que subiu depois da troca.
        """
        self.vagas = 4
        self.contexto_max = 131072
        self.tokens_prompt = 10

    def estado(self) -> dict:
        """Estado mínimo do contrato com o modelo e o perfil vivos.

        @return dict compatível com `/api/estado`.
        @llmdoc O núcleo sobrescreve `vagas` com a capacidade da fila; o perfil do controlador lê `vagas` e
                `contexto_max` do estado da fila, por isso a fila do teste é recriada quando as vagas mudam.
        """
        return {"estado": "ocioso", "fila": 0, "contexto_usado": 0, "contexto_max": self.contexto_max,
                "modelo": QWEN4, "modelo_nome": QWEN4, "vagas": self.vagas,
                "modelo_ativo": {"id": QWEN4, "nome": QWEN4, "gdn_mxfp4_modo": 0}, "requisicao_atual": None}

    def conferir_pedido(self, pedido: dict) -> None:
        """Confere o contexto como o motor real, com o prompt fixo de `tokens_prompt`.

        @param pedido pedido do contrato.
        @return None quando cabe.
        @throws PedidoInvalido estouro de contexto (`orcamento_saida`).
        @llmdoc Mesma função de recusa dos motores reais.
        """
        orcamento_saida(self.tokens_prompt, pedido.get("max_tokens"), self.contexto_max)

    def gerar(self, pedido: dict):
        """Gera um texto curto.

        @param pedido pedido do contrato.
        @return Iterator[dict] eventos do contrato.
        @llmdoc Só para o caminho feliz do 200.
        """
        yield {"tipo": "inicio", "id": pedido.get("id"), "tokens_prompt": self.tokens_prompt,
               "tokens_reaproveitados": 0}
        yield {"tipo": "texto", "delta": "ok"}
        yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 1, "metricas": {}}

    def contar_tokens(self, *_argumentos, **_nomeados) -> int:
        """Contagem fixa.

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


def configuracao_lote(caminho: Path, vagas: int, contexto: int, pesos: str = "C:\\p", gdn: int = 0,
                      motor_dll: str | None = None) -> str:
    """Grava uma configuração de lote cujo perfil aponta um manifesto com `contexto=<contexto>`.

    @param caminho destino da configuração (o manifesto vai ao lado, com o prefixo `manifesto-`).
    @param vagas N do perfil. @param contexto T por vaga, no `contexto=` do manifesto.
    @param pesos valor do `pesos=` do manifesto (uma pasta com `config.json` dá o modelo da configuração).
    @param gdn `gdn_mxfp4=` do manifesto (0 = sem a opção, o modo INT8).
    @param motor_dll `motor_dll` do perfil (a DLL que identifica a produção viva), ou None sem a chave.
    @return str caminho da configuração.
    @llmdoc O T por vaga sai só do `contexto=` do manifesto do perfil (`ler_perfil_configuracao`, como no
            `MotorReal`); o perfil não traz a chave `contexto`.
    """
    argumentos = ["host.exe", "persistente.hsaco", f"pesos={pesos}", "modo=serve", f"contexto={contexto}"]
    if gdn:
        argumentos.append(f"gdn_mxfp4={gdn}")
    manifesto = _gravar_json(caminho.with_name("manifesto-" + caminho.name), {"argumentos_HOST": argumentos})
    perfil = {"manifesto_referencia": manifesto}
    if motor_dll is not None:
        perfil["motor_dll"] = motor_dll
    return _gravar_json(caminho, {"vagas": vagas, "perfis_vagas": {str(vagas): perfil}})


def configuracao_uma_vaga(caminho: Path, contexto: int, pesos: str = "C:\\p", vagas_explicitas: bool = True,
                          gdn: int = 0) -> str:
    """Grava uma configuração de uma vaga fora do lote (sessão aberta) com o manifesto ao lado.

    @param caminho destino da configuração (o manifesto vai ao lado, com o prefixo `manifesto-`).
    @param contexto `contexto=` do manifesto.
    @param pesos valor do `pesos=` do manifesto; acima de 262.144 tem de ser uma pasta com `config.json` (a regra do
           contexto lê o `max_position_embeddings` dela), e uma pasta assim também dá o modelo da configuração.
    @param vagas_explicitas grava `vagas: 1` na configuração (sem a chave, uma vaga é o padrão do `MotorReal`).
    @param gdn `gdn_mxfp4=` do manifesto (0 = sem a opção, o modo INT8; o `-fast` do Qwen4 é 3).
    @return str caminho da configuração.
    @llmdoc O perfil sai do `contexto=` do manifesto mais as `opcoes_acrescentadas`, como na produção de 1 vaga.
    """
    argumentos = ["host.exe", "persistente.hsaco", f"pesos={pesos}", "modo=serve", f"contexto={contexto}",
                  "prefill_prompt_tokens=8000"]
    if gdn:
        argumentos.append(f"gdn_mxfp4={gdn}")
    manifesto = _gravar_json(caminho.with_name("manifesto-" + caminho.name), {"argumentos_HOST": argumentos})
    configuracao = {"manifesto_referencia": manifesto, "opcoes_acrescentadas": ["prefill_sessao=aberta"]}
    if vagas_explicitas:
        configuracao["vagas"] = 1
    return _gravar_json(caminho, configuracao)


def montar_catalogo(pasta: Path) -> Path:
    """Grava um `producoes.json` com perfis de lote e de uma vaga para o Qwen4 e o Flash-Next.

    @param pasta pasta temporária.
    @return Path do `producoes.json`.
    @llmdoc Qwen4: 4×131072 (padrão), 2×262144 (lote de 2, lado `lote2`, `"modelo"`), 1×1048576 (uma vaga do
            servidor E17-R2, lado `producao`, pelo `contexto=` do manifesto, com a pasta de pesos do Qwen4, cujo
            `max_position_embeddings` a regra do contexto lê) e uma produção sem configuração
            (indisponível). Flash-Next: 4×65536 (padrão) e 1×262144 (uma vaga desta árvore, lado `vagas1`, com
            `vagas: 1` na configuração). As produções padrão apontam pastas de pesos com o `config.json` da família
            e, no `-fast`, o `gdn_mxfp4=` (1 no Flash-Next, 3 no Qwen4), para o modelo delas sair da configuração.
    """
    def lote(nome: str, vagas: int, contexto: int, familia: str = "flash", gdn: int = 0) -> str:
        """Configuração de lote na pasta do catálogo, com os pesos da família.

        @param nome arquivo. @param vagas N. @param contexto T por vaga. @param familia `flash` ou `qwen4`.
        @param gdn `gdn_mxfp4=` (0 sem a opção).
        @return str caminho da configuração.
        @llmdoc Auxiliar de `montar_catalogo`.
        """
        return configuracao_lote(pasta / nome, vagas, contexto, pasta_pesos(pasta, familia), gdn)

    def uma_vaga(nome: str, contexto: int, vagas_explicitas: bool, pesos: str = "C:\\p") -> str:
        """Configuração de uma vaga na pasta do catálogo (`configuracao_uma_vaga`).

        @param nome arquivo. @param contexto `contexto=`. @param vagas_explicitas grava `vagas: 1`.
        @param pesos `pesos=` do manifesto.
        @return str caminho da configuração.
        @llmdoc Auxiliar de `montar_catalogo`.
        """
        return configuracao_uma_vaga(pasta / nome, contexto, pesos, vagas_explicitas)

    producoes = {
        "B41439RMP17": {"lado": "lote4", "configuracao": lote("flash.json", 4, 65536)},
        "B41439RMP17B1": {"lado": "vagas1", "modelo": "Qwen3.8-Flash-Next",
                          "configuracao": uma_vaga("flash-1.json", 262144, True, pasta_pesos(pasta, "flash"))},
        "B41439RMP17FAST": {"lado": "lote4", "configuracao": lote("flash-fast.json", 4, 65536, gdn=1)},
        "QWEN435BA3B": {"lado": "lote4", "configuracao": lote("qwen4.json", 4, 131072, "qwen4")},
        "QWEN435BA3BFAST": {"lado": "lote4", "configuracao": lote("qwen4-fast.json", 4, 131072, "qwen4", 3)},
        "QWEN435BA3B2": {"lado": "lote2", "modelo": QWEN4,
                         "configuracao": lote("qwen4-2.json", 2, 262144, "qwen4")},
        "QWEN435BA3B1M": {"lado": "producao", "modelo": QWEN4,
                          "configuracao": uma_vaga("motor-real-1m.json", 1048576, False, pasta_pesos(pasta, "qwen4"))},
        "QWEN435BA3BSEM": {"lado": "lote4", "modelo": QWEN4},
    }
    caminho = pasta / "producoes.json"
    _gravar_json(caminho, {CHAVE_PRODUCAO_PADRAO: dict(PADROES_CATALOGO), "producoes": producoes})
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
        self.registro = Registro(os.path.join(self._pasta.name, "m.sqlite"))
        self.rotas = Rotas()
        tradutor_openai.registrar_rotas(self.rotas)
        self.motor = _MotorPerfilFalso()
        self.trocas: list[str] = []
        self.controlador = ControladorTrocaModelo(
            caminho_catalogo=montar_catalogo(self.pasta), caminho_estado=self.pasta / "troca.json",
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
        @llmdoc Auxiliar.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.servidor.server_address[1], timeout=10)
        cabecalhos = {"Content-Type": "application/json"} if corpo is not None else {}
        if local:
            cabecalhos["X-Solicitacao-Local"] = "1"
        conexao.request(metodo, caminho, body=json.dumps(corpo).encode() if corpo is not None else None,
                        headers=cabecalhos)
        resposta = conexao.getresponse()
        dados = json.loads(resposta.read().decode("utf-8"))
        conexao.close()
        return resposta.status, dados

    def test_lista_perfis_do_catalogo_e_marca_o_ativo(self) -> None:
        """`/api/modelos`, `/v1/models` e `/api/estado` trazem os perfis do disco e o perfil vivo."""
        status, catalogo = self.requisitar("GET", "/api/modelos")
        self.assertEqual(status, 200)
        self.assertEqual(catalogo["perfil_ativo"]["id"], "4x131072")
        self.assertTrue(catalogo["perfil_ativo"]["catalogado"])
        qwen4 = next(m for m in catalogo["modelos"] if m["id"] == QWEN4)
        self.assertEqual([p["id"] for p in qwen4["perfis"]], ["4x131072", "2x262144", "1x1048576"])
        self.assertEqual([p["producao"] for p in qwen4["perfis"]], ["QWEN435BA3B", "QWEN435BA3B2", "QWEN435BA3B1M"])
        self.assertEqual([p["ativo"] for p in qwen4["perfis"]], [True, False, False])
        self.assertEqual([p["trocavel"] for p in qwen4["perfis"]], [True, True, False])
        self.assertEqual(qwen4["perfis"][2]["rotulo"], "1 slot × 1,048,576 tokens")
        self.assertEqual(qwen4["perfil_ativo"], "4x131072")
        self.assertEqual([i["producao"] for i in qwen4["perfis_indisponiveis"]], ["QWEN435BA3BSEM"])
        flash = next(m for m in catalogo["modelos"] if m["id"] == "Qwen3.8-Flash-Next")
        self.assertEqual(([p["id"] for p in flash["perfis"]], flash["perfil_ativo"]), (["4x65536", "1x262144"], None))
        self.assertEqual([(p["lado"], p["trocavel"]) for p in flash["perfis"]], [("lote4", True), ("vagas1", True)])

        status, modelos = self.requisitar("GET", "/v1/models")
        self.assertEqual(status, 200)
        primeiro = modelos["data"][0]
        self.assertEqual((primeiro["id"], primeiro["object"], primeiro["perfil_ativo"]), (QWEN4, "model", "4x131072"))
        self.assertEqual(primeiro["perfis"][1], {"id": "2x262144", "vagas": 2, "contexto": 262144,
                                                 "producao": "QWEN435BA3B2", "ativo": False, "trocavel": True,
                                                 "em_prova": False})

        status, estado = self.requisitar("GET", "/api/estado")
        self.assertEqual(status, 200)
        self.assertEqual(estado["perfil_ativo"]["rotulo"], "4 slots × 131,072 tokens")
        self.assertFalse(estado["troca_modelo"]["em_andamento"])
        self.assertIsNone(estado["partida_motor"])

    def test_perfil_vivo_fora_do_catalogo_aparece_como_esta(self) -> None:
        """Um perfil que subiu sem estar no catálogo é mostrado, nunca escondido."""
        self.motor.contexto_max = 65536
        _, estado = self.requisitar("GET", "/api/estado")
        self.assertEqual((estado["perfil_ativo"]["id"], estado["perfil_ativo"]["catalogado"]), ("4x65536", False))
        self.assertIsNone(estado["perfil_ativo"]["producao"])

    def test_troca_de_perfil_pela_API_reserva_a_fila_e_reconcilia_pelo_perfil(self) -> None:
        """Troca de perfil do mesmo modelo: 202, produção do perfil, 503 nos pedidos e conclusão só no perfil novo."""
        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "perfil": "4x131072"},
                                        local=True)
        self.assertEqual((status, corpo["ja_ativo"]), (200, True))

        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "perfil": "3x1"}, local=True)
        self.assertEqual(status, 400)
        self.assertIn("Available profiles: 4x131072 (4 slots × 131,072 tokens), 2x262144", corpo["erro"])

        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "perfil": "1x1048576"},
                                        local=True)
        self.assertEqual(status, 501)
        self.assertIn("cannot be switched to from the HTTP server: production QWEN435BA3B1M has lado=producao, and "
                      "only lote4, lote2, vagas1 productions", corpo["erro"])
        self.assertEqual(self.trocas, [])

        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "vagas": 2}, local=True)
        self.assertEqual(status, 202)
        self.assertEqual((corpo["producao"], corpo["perfil"], corpo["perfil_rotulo"]),
                         ("QWEN435BA3B2", "2x262144", "2 slots × 262,144 tokens"))
        self.assertEqual(self.trocas, ["QWEN435BA3B2"])

        status, erro = self.requisitar("POST", "/v1/chat/completions",
                                       {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual(status, 503)
        self.assertEqual(erro["error"]["code"], "model_switch_in_progress")

        _, troca = self.requisitar("GET", "/api/modelo/troca")
        self.assertTrue(troca["em_andamento"])
        self.assertEqual((troca["modelo"], troca["perfil"]), (QWEN4, "2x262144"))
        _, estado = self.requisitar("GET", "/api/estado")
        self.assertTrue(estado["troca_modelo"]["em_andamento"])

        status, _ = self.requisitar("POST", "/api/modelo/trocar", {"modelo": QWEN4, "perfil": "2x262144"},
                                    local=True)
        self.assertEqual(status, 409)

        self.motor.vagas, self.motor.contexto_max = 2, 262144
        fila = self.servidor.motor
        fila.vagas = 2
        _, troca = self.requisitar("GET", "/api/modelo/troca")
        self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "concluido"))
        status, resposta = self.requisitar("POST", "/v1/chat/completions",
                                           {"model": QWEN4, "messages": [{"role": "user", "content": "oi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(resposta["choices"][0]["message"]["content"], "ok")

    def test_troca_por_producao_de_perfil_escolhe_modelo_e_perfil(self) -> None:
        """`{"producao": "QWEN435BA3B2"}` resolve o modelo e o perfil pelo catálogo."""
        status, corpo = self.requisitar("POST", "/api/modelo/trocar", {"producao": "QWEN435BA3B2"}, local=True)
        self.assertEqual((status, corpo["modelo"], corpo["perfil"]), (202, QWEN4, "2x262144"))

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
        self.assertIn("{\"modelo\": \"Qwen4-35B-A3B\", \"perfil\": \"2x262144\"}", mensagem)

        self.motor.tokens_prompt = 600000
        _, erro = self.requisitar("POST", "/v1/chat/completions",
                                  {"model": QWEN4, "max_tokens": 1000, "messages": [{"role": "user", "content": "x"}]})
        self.assertIn("The profile 1 slot × 1,048,576 tokens of the same model fits, but it cannot be switched to "
                      "from the HTTP server: production QWEN435BA3B1M has lado=producao", erro["error"]["message"])

    def test_troca_para_perfil_de_uma_vaga_desta_arvore(self) -> None:
        """O perfil `vagas1` de outro modelo troca pelo mesmo roteiro (202), sem o 501 do lado `producao`."""
        status, corpo = self.requisitar("POST", "/api/modelo/trocar",
                                        {"modelo": "Qwen3.8-Flash-Next", "perfil": "1x262144"}, local=True)
        self.assertEqual((status, corpo["producao"], corpo["perfil_rotulo"]),
                         (202, "B41439RMP17B1", "1 slot × 262,144 tokens"))
        self.assertEqual(self.trocas, ["B41439RMP17B1"])


class TestesLeituraPerfil(unittest.TestCase):
    """Leitura de vagas e contexto de uma configuração de produção."""

    def test_lote_e_uma_vaga(self) -> None:
        """Lote e uma vaga pelo `contexto=` do manifesto; sem `contexto=`, erro explícito."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            catalogo = json.loads(montar_catalogo(pasta).read_text(encoding="utf-8"))["producoes"]
            self.assertEqual(ler_perfil_configuracao(catalogo["QWEN435BA3B2"]["configuracao"]), (2, 262144))
            self.assertEqual(ler_perfil_configuracao(catalogo["QWEN435BA3B1M"]["configuracao"]), (1, 1048576))
            sem = _gravar_json(pasta / "sem.json", {"argv": ["host.exe", "h.hsaco", "modo=serve"]})
            with self.assertRaises(ValueError):
                ler_perfil_configuracao(sem)

    def test_uma_vaga_pelo_lote_le_o_perfil_1(self) -> None:
        """Com `vagas` 1 e `perfis_vagas["1"]`, contexto e DLL saem do perfil de lote, não do topo (sessão)."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            manifesto = _gravar_json(pasta / "manifesto-lote-1.json", {"argumentos_HOST": [
                "host.exe", "persistente.hsaco", "pesos=C:\\p", "modo=serve", "contexto=262144", "gdn_mxfp4=1"]})
            topo = _gravar_json(pasta / "manifesto-sessao.json", {"argumentos_HOST": [
                "host.exe", "persistente.hsaco", "pesos=C:\\p", "modo=serve", "contexto=131072"]})
            configuracao = _gravar_json(pasta / "fast-1.json", {
                "vagas": 1, "manifesto_referencia": topo, "motor_dll": "C:\\mk395\\build\\SESSAO\\mk395_motor.dll",
                "perfis_vagas": {"1": {"manifesto_referencia": manifesto,
                                       "motor_dll": "C:\\mk395\\build\\LOTE\\mk395_motor.dll"}}})
            self.assertEqual(catalogo_modelos.ler_perfil_e_dll_configuracao(configuracao),
                             (1, 262144, ("lote", "mk395_motor.dll")))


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
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "exige pesos= no argv"):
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
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "sem max_position_embeddings"):
                conferir_contexto_do_perfil(1, 524288, str(sem_limite))
            with self.assertRaisesRegex(LimiteDosPesosIlegivel, "config.json dos pesos ilegível") as recusa:
                conferir_contexto_do_perfil(1, 524288, str(pasta / "inexistente"))
            self.assertIsInstance(recusa.exception.__cause__, OSError)

    def test_catalogo_e_troca_recusam_perfil_fora_da_regra(self) -> None:
        """O seletor não oferece lote fora da lista, 1×2097152 nem o 1M sem `config.json`; a troca fora da regra é 400.

        @return None
        @llmdoc O 1×1048576 do Qwen4 continua listado (lado `producao`, não trocável). Os perfis de lote acima da lista
                CONTEXTOS_PERFIL_LOTE (2×1048576, e 1×524288 com `perfis_vagas["1"]` e um `pesos=` sem `config.json`)
                vão com `motivo_contexto_de_lote`, sem ler os pesos; o 1×2097152 fora do lote, com o motivo dos pesos
                de `motivo_regra_contexto`; e o 1×1048576 fora do lote cujo `pesos=` não tem `config.json`, com
                MOTIVO_LIMITE_DOS_PESOS_ILEGIVEL, que nomeia o arquivo.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = montar_catalogo(pasta)
            dados = json.loads(caminho.read_text(encoding="utf-8"))
            dados["producoes"]["QWEN435BA3B21M"] = {
                "lado": "lote2", "modelo": QWEN4,
                "configuracao": configuracao_lote(pasta / "qwen4-2-1m.json", 2, 1048576, pasta_pesos(pasta, "qwen4"))}
            dados["producoes"]["QWEN435BA3BL1512K"] = {
                "lado": "vagas1", "modelo": QWEN4,
                "configuracao": configuracao_lote(pasta / "qwen4-l1-512k.json", 1, 524288, str(pasta / "sem-pesos"))}
            dados["producoes"]["QWEN435BA3B2M"] = {
                "lado": "vagas1", "modelo": QWEN4,
                "configuracao": configuracao_uma_vaga(pasta / "qwen4-2m.json", 2097152, pasta_pesos(pasta, "qwen4"))}
            dados["producoes"]["QWEN435BA3B1MSEM"] = {
                "lado": "vagas1", "modelo": QWEN4,
                "configuracao": configuracao_uma_vaga(pasta / "qwen4-1m-sem.json", 1048576, str(pasta / "sem-pesos"))}
            _gravar_json(caminho, dados)
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            qwen4 = next(m for m in controlador.listar_modelos(_MotorPerfilFalso().estado()) if m["id"] == QWEN4)
            self.assertEqual([p["id"] for p in qwen4["perfis"]], ["4x131072", "2x262144", "1x1048576"])
            motivos = {i["producao"]: i["motivo"] for i in qwen4["perfis_indisponiveis"]}
            self.assertEqual(motivos["QWEN435BA3B1MSEM"], catalogo_modelos.MOTIVO_LIMITE_DOS_PESOS_ILEGIVEL)
            self.assertIn("weights config.json", motivos["QWEN435BA3B1MSEM"])
            self.assertEqual(motivos["QWEN435BA3B21M"],
                             "profile 2 slots × 1,048,576 tokens is refused: batch profiles (perfis_vagas) accept only "
                             "262,144, 131,072, 65,536 tokens per slot")
            self.assertEqual(motivos["QWEN435BA3BL1512K"],
                             "profile 1 slot × 524,288 tokens is refused: batch profiles (perfis_vagas) accept only "
                             "262,144, 131,072, 65,536 tokens per slot")
            self.assertEqual(motivos["QWEN435BA3B2M"],
                             "profile 1 slot × 2,097,152 tokens is refused: the context is above the "
                             "max_position_embeddings of the weights (1,048,576 tokens)")
            fila = FilaMultiplexada(_MotorPerfilFalso(), test_lote.RegistroMemoria())
            for corpo in ({"modelo": QWEN4, "perfil": "2x1048576"}, {"modelo": QWEN4, "vagas": 4, "contexto": 524288}):
                with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as recusa:
                    controlador.solicitar_troca(corpo, fila)
                self.assertEqual(recusa.exception.status, 400)
                self.assertIn("contexts above 262,144 tokens per slot are served only with 1 slot",
                              recusa.exception.mensagem)
            self.assertTrue(fila.reservar_troca_modelo())


class TestesProducaoPadraoDoCatalogo(unittest.TestCase):
    """A produção padrão de cada modelo sai do `producoes.json` (CHAVE_PRODUCAO_PADRAO), nunca do código.

    @llmdoc Promover é editar a chave: com as produções R102 como padrão, o perfil ativo, a lista de modelos e a troca
            apontam para elas, no modelo normal e no `-fast`; a 10.1 ainda no ar depois da promoção é separada da R102
            pela DLL viva; modelo sem padrão, com padrão fora de `producoes`, com padrão cuja configuração serve outro
            modelo ou com padrão de perfil recusado sai com o motivo em `perfis_indisponiveis` e a troca para ele é
            recusada com 400. O pedido por `producao` lê o catálogo em vigor mesmo com o cache quente, pedido
            contraditório é 400 e o perfil declarado que sobe outro modelo fica indisponível.
    """

    def setUp(self) -> None:
        """Catálogo temporário com as produções R102 cadastradas ao lado das 10.1.

        @return None
        @llmdoc As R102 têm `lado` lote4 e o mesmo perfil das 10.1 (4×65536 no Flash-Next, 4×131072 no Qwen4), sem o
                campo `"modelo"`, como no catálogo vivo.
        """
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.pasta = Path(self._tmp.name)
        self.caminho = montar_catalogo(self.pasta)
        self.dados = json.loads(self.caminho.read_text(encoding="utf-8"))
        for codigo, berco, contexto, familia, gdn, dll in (
                ("B41439RMP17", None, 65536, "flash", 0, "RMP17-101"),
                ("B41439RMP17R102", "B73-J3-R102", 65536, "flash", 0, "RMP17-R102"),
                ("B41439RMP17FASTR102", "B73-J3-FAST-R102", 65536, "flash", 1, "FAST-R102"),
                ("QWEN435BA3BR102", "QWEN4-35B-A3B-R102", 131072, "qwen4", 0, "QWEN4-R102"),
                ("QWEN435BA3BFASTR102", "QWEN4-35B-A3B-FAST-R102", 131072, "qwen4", 3, "QWEN4-FAST-R102")):
            self.dados["producoes"][codigo] = {
                "lado": "lote4", "berco": berco,
                "configuracao": configuracao_lote(self.pasta / f"{codigo}.json", 4, contexto,
                                                  pasta_pesos(self.pasta, familia), gdn,
                                                  f"C:\\mk395\\build\\{dll}\\mk395_motor.dll")}
        self.trocas: list[str] = []

    def controlador(self, padroes: dict) -> ControladorTrocaModelo:
        """Grava o catálogo com a chave de padrões pedida e devolve um controlador novo sobre ele.

        @param padroes valor da chave CHAVE_PRODUCAO_PADRAO (ou None para tirar a chave).
        @return ControladorTrocaModelo com executor que só anota a produção.
        @llmdoc Controlador novo a cada chamada: sem cache de uma leitura anterior.
        """
        dados = dict(self.dados)
        if padroes is None:
            dados.pop(CHAVE_PRODUCAO_PADRAO, None)
        else:
            dados[CHAVE_PRODUCAO_PADRAO] = padroes
        _gravar_json(self.caminho, dados)
        return ControladorTrocaModelo(caminho_catalogo=self.caminho, caminho_estado=self.pasta / "troca.json",
                                      executor=lambda entrada, *_resto: self.trocas.append(entrada["producao"]),
                                      habilitar_troca=True)

    @staticmethod
    def estado(modelo: str, modo: int, contexto: int, dll_pasta: str | None = None) -> dict:
        """Estado vivo de um motor de 4 vagas no modelo e modo pedidos.

        @param modelo ID base do modelo. @param modo `gdn_mxfp4_modo`. @param contexto T por vaga.
        @param dll_pasta pasta da DLL viva publicada em `modelo_ativo` (como o `MotorReal`), ou None sem DLL.
        @return dict no formato do `estado()` da fila.
        @llmdoc O ID público sai do `modelo_ativo` com o modo, como no motor real.
        """
        ativo = modelo if modo == 0 else modelo + "-fast"
        modelo_ativo = {"id": ativo, "nome": ativo, "gdn_mxfp4_modo": modo}
        if dll_pasta is not None:
            modelo_ativo.update(dll="mk395_motor.dll", dll_pasta=dll_pasta)
        return {"estado": "ocioso", "fila": 0, "em_curso": 0, "requisicao_atual": None, "vagas": 4,
                "contexto_max": contexto, "modelo": ativo, "modelo_nome": ativo, "gdn_mxfp4_modo": modo,
                "gdn_mxfp4": modo != 0, "modelo_ativo": modelo_ativo}

    def test_r102_promovida_pelo_catalogo_e_reconhecida_no_ar(self) -> None:
        """Com as R102 como padrão, a R102 no ar é o perfil ativo do modelo dela, normal ou `-fast`."""
        padroes = {"Qwen3.8-Flash-Next": "B41439RMP17R102", "Qwen3.8-Flash-Next-fast": "B41439RMP17FASTR102",
                   QWEN4: "QWEN435BA3BR102", "Qwen4-35B-A3B-fast": "QWEN435BA3BFASTR102"}
        controlador = self.controlador(padroes)
        for base, modo, contexto, esperado, berco, dll in (
                ("Qwen3.8-Flash-Next", 0, 65536, "B41439RMP17R102", "B73-J3-R102", "RMP17-R102"),
                ("Qwen3.8-Flash-Next", 1, 65536, "B41439RMP17FASTR102", "B73-J3-FAST-R102", "FAST-R102"),
                (QWEN4, 0, 131072, "QWEN435BA3BR102", "QWEN4-35B-A3B-R102", "QWEN4-R102"),
                (QWEN4, 3, 131072, "QWEN435BA3BFASTR102", "QWEN4-35B-A3B-FAST-R102", "QWEN4-FAST-R102")):
            with self.subTest(producao=esperado):
                estado = self.estado(base, modo, contexto, dll)
                perfil = controlador.perfil_ativo(estado)
                self.assertEqual((perfil["producao"], perfil["catalogado"], perfil["casado_por_dll"]),
                                 (esperado, True, True))
                item = next(m for m in controlador.listar_modelos(estado) if m["ativo"])
                self.assertEqual((item["producao"], item["berco"]), (esperado, berco))
                padrao = [p["producao"] for p in item["perfis"] if p["padrao"]]
                self.assertEqual(padrao, [esperado])
                self.assertNotIn(esperado.replace("R102", ""), [p["producao"] for p in item["perfis"]])
        status, corpo = controlador.solicitar_troca({"modelo": "Qwen4-35B-A3B-fast"},
                                                    self.estado("Qwen3.8-Flash-Next", 1, 65536, "FAST-R102"))
        self.assertEqual((status, corpo["producao"]), (202, "QWEN435BA3BFASTR102"))
        self.assertEqual(self.trocas, ["QWEN435BA3BFASTR102"])

    def test_101_no_ar_depois_da_promocao_nao_aparece_como_r102(self) -> None:
        """Catálogo já promovido e a 10.1 ainda no ar (mesmo modelo e perfil): a DLL viva separa as duas.

        @return None
        @llmdoc O perfil ativo sai sem produção (`catalogado` false), a troca para o modelo ou para o perfil 4×65536
                vai à R102 (202, não "já ativo") e a troca em andamento para a R102 só conclui quando a DLL viva é a
                dela.
        """
        padroes = dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"})
        controlador = self.controlador(padroes)
        vivo_101 = self.estado("Qwen3.8-Flash-Next", 0, 65536, "RMP17-101")
        perfil = controlador.perfil_ativo(vivo_101)
        self.assertEqual((perfil["id"], perfil["producao"], perfil["catalogado"]), ("4x65536", None, False))
        for corpo in ({"modelo": "Qwen3.8-Flash-Next"}, {"modelo": "Qwen3.8-Flash-Next", "perfil": "4x65536"},
                      {"producao": "B41439RMP17R102"}):
            with self.subTest(corpo=corpo):
                (self.pasta / "troca.json").unlink(missing_ok=True)
                status, resposta = controlador.solicitar_troca(corpo, vivo_101)
                self.assertEqual((status, resposta["producao"]), (202, "B41439RMP17R102"))
        troca = controlador.estado_troca_vivo(vivo_101, "4x65536")
        self.assertTrue(troca["em_andamento"])
        vivo_r102 = self.estado("Qwen3.8-Flash-Next", 0, 65536, "RMP17-R102")
        troca = controlador.estado_troca_vivo(vivo_r102, "4x65536")
        self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "concluido"))

    def test_padrao_que_serve_outro_modelo_fica_indisponivel(self) -> None:
        """Padrão cujo modelo, tirado da configuração, não é o da chave: motivo em `perfis_indisponiveis` e troca 400.

        @return None
        @llmdoc Erro de digitação na chave (o INT8 como padrão do `-fast`): a configuração sobe o modo 0, então a
                produção não serve o `-fast`.
        """
        padroes = dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next-fast": "B41439RMP17"})
        controlador = self.controlador(padroes)
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        item = next(m for m in controlador.listar_modelos(estado) if m["id"] == "Qwen3.8-Flash-Next-fast")
        self.assertEqual((item["producao"], item["disponivel"]), (None, False))
        self.assertEqual(item["perfis_indisponiveis"][0],
                         {"producao": "B41439RMP17",
                          "motivo": "default production serves Qwen3.8-Flash-Next, not Qwen3.8-Flash-Next-fast"})
        with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
            controlador.solicitar_troca({"modelo": "Qwen3.8-Flash-Next-fast"}, estado)
        self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_modelo_sem_padrao_ou_com_padrao_fora_do_catalogo_e_erro_explicito(self) -> None:
        """Sem padrão (ou com padrão fora de `producoes`): motivo em `perfis_indisponiveis` e troca recusada (400)."""
        padroes = dict(PADROES_CATALOGO)
        del padroes["Qwen4-35B-A3B-fast"]
        padroes["Qwen3.8-Flash-Next-fast"] = "NAOEXISTE"
        controlador = self.controlador(padroes)
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        por_id = {m["id"]: m for m in controlador.listar_modelos(estado)}
        sem = por_id["Qwen4-35B-A3B-fast"]
        self.assertEqual((sem["producao"], sem["berco"], sem["disponivel"]), (None, None, False))
        self.assertIn(CHAVE_PRODUCAO_PADRAO, sem["perfis_indisponiveis"][0]["motivo"])
        fora = por_id["Qwen3.8-Flash-Next-fast"]
        self.assertEqual((fora["producao"], fora["disponivel"]), (None, False))
        self.assertEqual(fora["perfis_indisponiveis"][0]["producao"], "NAOEXISTE")
        for modelo in ("Qwen4-35B-A3B-fast", "Qwen3.8-Flash-Next-fast"):
            with self.subTest(modelo=modelo), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca({"modelo": modelo}, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])
        sem_chave = self.controlador(None)
        modelos = sem_chave.listar_modelos(estado)
        self.assertTrue(all(m["producao"] is None and (m["ativo"] or not m["disponivel"]) for m in modelos))
        self.assertTrue(all(CHAVE_PRODUCAO_PADRAO in m["perfis_indisponiveis"][0]["motivo"] for m in modelos))
        with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
            sem_chave.solicitar_troca({"modelo": QWEN4}, estado)
        self.assertEqual(caso.exception.status, 400)
        self.assertIn(CHAVE_PRODUCAO_PADRAO, caso.exception.mensagem)
        self.assertEqual(self.trocas, [])

    def test_modelo_sem_padrao_recusa_troca_com_perfil_explicito(self) -> None:
        """Modelo sem produção padrão recusa (400) também a troca para um perfil declarado por `"modelo"`."""
        padroes = dict(PADROES_CATALOGO)
        del padroes[QWEN4]
        controlador = self.controlador(padroes)
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        for corpo in ({"modelo": QWEN4, "perfil": "2x262144"}, {"modelo": QWEN4, "vagas": 2},
                      {"producao": "QWEN435BA3B2"}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca(corpo, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_producao_fora_dos_perfis_tem_o_modelo_pela_configuracao(self) -> None:
        """A 10.1 depois da promoção da R102 (sem `"modelo"`, fora dos perfis) tem o modelo tirado da configuração.

        @return None
        @llmdoc A troca externa de volta para a 10.1 grava só `producao` no arquivo de estado; a reconciliação
                conclui com o Flash-Next vivo no perfil dela, pelo `config.json` da pasta do `pesos=` da configuração.
        """
        padroes = dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"})
        controlador = self.controlador(padroes)
        _gravar_json(self.pasta / "troca.json", {"em_andamento": True, "fase": "trocando", "producao": "B41439RMP17",
                                                 "atualizado_em": datetime.now(timezone.utc).isoformat()})
        estado = controlador.ler_estado_troca("Qwen3.8-Flash-Next", "4x65536", saudavel=True)
        self.assertEqual((estado["modelo"], estado["em_andamento"], estado["fase"]),
                         ("Qwen3.8-Flash-Next", False, "concluido"))

    def test_troca_para_producao_fora_dos_perfis_compara_tambem_o_perfil(self) -> None:
        """Perfil irmão com a mesma DLL de lote no ar: a troca para a 10.1 fora dos perfis só conclui no perfil dela.

        @return None
        @llmdoc O perfil 2×131072 do Flash-Next usa a mesma DLL de lote da B41439RMP17 (4×65536); com a B2 no ar e o
                arquivo de estado pedindo a B41439RMP17 (fora dos perfis depois da promoção da R102), o modelo e a DLL
                batem, mas o perfil não: a troca continua em andamento até o 4×65536 subir.
        """
        self.dados["producoes"]["B41439RMP17B2"] = {
            "lado": "lote2", "modelo": "Qwen3.8-Flash-Next",
            "configuracao": configuracao_lote(self.pasta / "flash-b2.json", 2, 131072, pasta_pesos(self.pasta, "flash"),
                                              0, "C:\\mk395\\build\\RMP17-101\\mk395_motor.dll")}
        controlador = self.controlador(dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"}))
        _gravar_json(self.pasta / "troca.json", {"em_andamento": True, "fase": "trocando", "producao": "B41439RMP17",
                                                 "atualizado_em": datetime.now(timezone.utc).isoformat()})
        dll = catalogo_modelos.chave_dll("C:\\mk395\\build\\RMP17-101\\mk395_motor.dll")
        troca = controlador.ler_estado_troca("Qwen3.8-Flash-Next", "2x131072", dll, saudavel=True)
        self.assertEqual((troca["em_andamento"], troca["perfil"]), (True, "4x65536"))
        troca = controlador.ler_estado_troca("Qwen3.8-Flash-Next", "4x65536", dll, saudavel=True)
        self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "concluido"))

    def test_troca_pedida_para_producao_fora_dos_perfis_e_recusada(self) -> None:
        """`{"producao": <10.1 depois da promoção>}`: 400 explícito, com o modelo no ar ou outro."""
        controlador = self.controlador(dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"}))
        for estado in (self.estado(QWEN4, 0, 131072), self.estado("Qwen3.8-Flash-Next", 0, 65536, "RMP17-101")):
            with self.subTest(modelo=estado["modelo"]), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca({"producao": "B41439RMP17"}, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_dll_da_producao_fora_dos_perfis_sem_contexto_no_argv(self) -> None:
        """Configuração com `motor_dll` e sem `contexto=`: a DLL continua lida, e a troca não conclui com outra DLL."""
        manifesto = _gravar_json(self.pasta / "manifesto-sem-contexto.json", {"argumentos_HOST": [
            "host.exe", "persistente.hsaco", f"pesos={pasta_pesos(self.pasta, 'flash')}", "modo=serve"]})
        self.dados["producoes"]["B41439RMP17"]["configuracao"] = _gravar_json(
            self.pasta / "sem-contexto.json", {"vagas": 4, "perfis_vagas": {"4": {
                "manifesto_referencia": manifesto, "motor_dll": "C:\\mk395\\build\\RMP17-101\\mk395_motor.dll"}}})
        controlador = self.controlador(dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"}))
        _gravar_json(self.pasta / "troca.json", {"em_andamento": True, "fase": "trocando", "producao": "B41439RMP17",
                                                 "atualizado_em": datetime.now(timezone.utc).isoformat()})
        outra = catalogo_modelos.chave_dll("C:\\mk395\\build\\RMP17-R102\\mk395_motor.dll")
        self.assertTrue(controlador.ler_estado_troca("Qwen3.8-Flash-Next", "4x65536", outra,
                                                     saudavel=True)["em_andamento"])
        (self.pasta / "troca.json").unlink()
        with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
            controlador.solicitar_troca({"producao": "B41439RMP17"}, self.estado(QWEN4, 0, 131072))
        self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_padrao_com_perfil_recusado_fica_indisponivel_e_a_troca_e_recusada(self) -> None:
        """Padrão do modelo certo cujo perfil é recusado: deixa de ser padrão, sai o motivo e a troca dá 400.

        @return None
        @llmdoc A R102 do Qwen4 sobe o Qwen4 (`config.json` da família), mas o manifesto dela pede 4×524288, fora dos
                contextos do lote: ela vai a `perfis_indisponiveis` e não dispara, nem pelo modelo nem pela produção.
        """
        self.dados["producoes"]["QWEN435BA3BR102"]["configuracao"] = configuracao_lote(
            self.pasta / "qwen4-r102-fora.json", 4, 524288, pasta_pesos(self.pasta, "qwen4"), 0,
            "C:\\mk395\\build\\QWEN4-R102\\mk395_motor.dll")
        controlador = self.controlador(dict(PADROES_CATALOGO, **{QWEN4: "QWEN435BA3BR102"}))
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        item = next(m for m in controlador.listar_modelos(estado) if m["id"] == QWEN4)
        self.assertEqual((item["producao"], item["disponivel"]), (None, False))
        self.assertIn("QWEN435BA3BR102", [i["producao"] for i in item["perfis_indisponiveis"]])
        self.assertNotIn("QWEN435BA3BR102", [p["producao"] for p in item["perfis"]])
        for corpo in ({"modelo": QWEN4}, {"producao": "QWEN435BA3BR102"}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca(corpo, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_promocao_com_o_controlador_em_uso_vale_no_pedido_por_producao(self) -> None:
        """Catálogo promovido com o cache quente: a 10.1 rebaixada é recusada e a R102 promovida troca (sem 500).

        @return None
        @llmdoc O `/api/estado` enche o cache com a 10.1 como padrão; a promoção edita só a chave. O pedido por
                `producao` relê o disco: `{"producao": "B41439RMP17"}` dá 400 e `{"producao": "B41439RMP17R102"}` dá 202
                com a R102, o mesmo controlador nos dois.
        """
        controlador = self.controlador(dict(PADROES_CATALOGO))
        estado = self.estado(QWEN4, 0, 131072)
        controlador.perfil_ativo(estado)
        controlador.listar_modelos(estado)
        _gravar_json(self.caminho, dict(self.dados, **{CHAVE_PRODUCAO_PADRAO: dict(
            PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"})}))
        with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
            controlador.solicitar_troca({"producao": "B41439RMP17"}, estado)
        self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])
        status, corpo = controlador.solicitar_troca({"producao": "B41439RMP17R102"}, estado)
        self.assertEqual((status, corpo["producao"], corpo["perfil"]), (202, "B41439RMP17R102", "4x65536"))
        self.assertEqual(self.trocas, ["B41439RMP17R102"])

    def test_pedido_contraditorio_e_recusado(self) -> None:
        """`producao` com `modelo`, ou com perfil, é 400: uma escolha não descarta a outra em silêncio."""
        controlador = self.controlador(dict(PADROES_CATALOGO))
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        for corpo in ({"modelo": QWEN4, "producao": "QWEN435BA3B2"},
                      {"producao": "QWEN435BA3B2", "perfil": "4x131072"},
                      {"producao": "QWEN435BA3B2", "vagas": 2},
                      {"producao": "QWEN435BA3B2", "contexto": 262144}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca(corpo, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_perfil_declarado_que_sobe_outro_modelo_fica_indisponivel(self) -> None:
        """Produção com `"modelo"` cuja configuração sobe outro modelo: indisponível com o motivo e sem troca.

        @return None
        @llmdoc Declarada como 2×262144 do Qwen4 `-fast`, mas o manifesto não liga o `gdn_mxfp4`: sobe o Qwen4 INT8.
        """
        self.dados["producoes"]["QWEN435BA3BFASTB2"] = {
            "lado": "lote2", "modelo": "Qwen4-35B-A3B-fast",
            "configuracao": configuracao_lote(self.pasta / "qwen4-fast-b2.json", 2, 262144,
                                              pasta_pesos(self.pasta, "qwen4"), 0,
                                              "C:\\mk395\\build\\QWEN4-FAST-B2\\mk395_motor.dll")}
        controlador = self.controlador(dict(PADROES_CATALOGO))
        estado = self.estado("Qwen3.8-Flash-Next", 0, 65536)
        item = next(m for m in controlador.listar_modelos(estado) if m["id"] == "Qwen4-35B-A3B-fast")
        self.assertNotIn("2x262144", [p["id"] for p in item["perfis"]])
        self.assertIn({"producao": "QWEN435BA3BFASTB2",
                       "motivo": "production serves Qwen4-35B-A3B, not Qwen4-35B-A3B-fast"},
                      item["perfis_indisponiveis"])
        for corpo in ({"modelo": "Qwen4-35B-A3B-fast", "perfil": "2x262144"}, {"producao": "QWEN435BA3BFASTB2"}):
            with self.subTest(corpo=corpo), self.assertRaises(catalogo_modelos.ErroTrocaModelo) as caso:
                controlador.solicitar_troca(corpo, estado)
            self.assertEqual(caso.exception.status, 400)
        self.assertEqual(self.trocas, [])

    def test_padrao_sem_motor_dll_nao_vira_ja_ativo_com_outra_dll_no_ar(self) -> None:
        """R102 promovida sem `motor_dll` e a 10.1 no ar com DLL publicada: sem produção identificada, a troca dispara.

        @return None
        @llmdoc Com a DLL viva, o casamento exige a mesma DLL; a produção sem `motor_dll` não se distingue da 10.1 e
                não responde "já ativo" por ela.
        """
        self.dados["producoes"]["B41439RMP17R102"]["configuracao"] = configuracao_lote(
            self.pasta / "flash-r102-sem-dll.json", 4, 65536, pasta_pesos(self.pasta, "flash"))
        controlador = self.controlador(dict(PADROES_CATALOGO, **{"Qwen3.8-Flash-Next": "B41439RMP17R102"}))
        vivo_101 = self.estado("Qwen3.8-Flash-Next", 0, 65536, "RMP17-101")
        perfil = controlador.perfil_ativo(vivo_101)
        self.assertEqual((perfil["producao"], perfil["catalogado"]), (None, False))
        status, corpo = controlador.solicitar_troca({"modelo": "Qwen3.8-Flash-Next"}, vivo_101)
        self.assertEqual((status, corpo["producao"]), (202, "B41439RMP17R102"))


class TestesFilaDica(unittest.TestCase):
    """A fila explica a recusa por contexto também no evento `erro` de `gerar`."""

    def test_evento_erro_de_contexto_ganha_a_dica(self) -> None:
        """O `erro` com `tokens_necessarios` sai com o texto da dica; sem dica ligada, inalterado."""
        class Motor:
            capacidade = 1

            def estado(self):
                return {"estado": "ocioso", "contexto_max": 100, "vagas": 1, "modelo": QWEN4}

            def gerar(self, pedido):
                yield PedidoInvalido("contexto_excedido", "too big", tokens_necessarios=150).evento()

        fila = FilaMultiplexada(Motor(), test_lote.RegistroMemoria())
        self.assertEqual(list(fila.gerar({"id": "a"}))[-1]["mensagem"], "too big")
        fila.definir_dica_contexto(lambda estado, tokens: "needs %d of %d" % (tokens, estado["contexto_max"]))
        self.assertEqual(list(fila.gerar({"id": "b"}))[-1]["mensagem"], "too big. needs 150 of 100")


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
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        self.assertIsNone(fila.estado()["partida_motor"])
        self.assertEqual(fila.iniciar_motor(), {"fase": "ready"})
        self.assertEqual(fila.estado()["partida_motor"]["fase"], "ready")
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")
        eventos = list(fila.gerar(tmr.pedido("primeiro pedido", id="p1")))
        self.assertEqual(eventos[-1]["tipo"], "fim")
        self.assertEqual(len(self.residente.trocas), 1)

    def test_uma_vaga_partida_abre_a_sessao_e_o_primeiro_pedido_nao_abre_outra(self) -> None:
        """Sessão contínua de uma vaga: a partida abre a troca; o primeiro pedido não abre outra."""
        motor = self.criar()
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.iniciar_motor()["fase"], "ready")
        self.assertEqual(len(self.residente.trocas), 1)
        eventos = list(fila.gerar(tmr.pedido("primeiro pedido")))
        self.assertEqual(eventos[-1]["tipo"], "fim")
        self.assertEqual(len(self.residente.trocas), 1)

    def test_reconciliacao_com_o_motor_vivo_de_uma_vaga(self) -> None:
        """Troca para um perfil `vagas1`: o estado do `MotorReal` de 1 vaga casa com o catálogo e conclui a troca.

        @return None.
        @llmdoc O `MotorReal` de sessão aberta a 262144 (carga de 262144) informa `vagas` 1 e `contexto_max` 262144, o
                mesmo par que `ler_perfil_configuracao` tira da configuração `vagas1` do catálogo (o `contexto=` do
                manifesto); com o arquivo de estado do roteiro em andamento para essa produção, a reconciliação conclui
                e solta a reserva da fila.
        """
        self.gravar_registro("262144")
        motor = self.criar(tmr.ARGV_SESSAO_KV_262K)
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        estado_vivo = fila.estado()
        self.assertEqual((estado_vivo["vagas"], estado_vivo["contexto_max"]), (1, 262144))
        modelo = catalogo_modelos.id_modelo_ativo(estado_vivo)
        caminho = montar_catalogo(self.pasta)
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        dados["producoes"].pop("B41439RMP17B1")
        pesos = pasta_pesos(self.pasta, "qwen4" if modelo.startswith("Qwen4") else "flash")
        manifesto = _gravar_json(self.pasta / "manifesto-perfil-1.json", {"argumentos_HOST": [
            "host.exe", "persistente.hsaco", f"pesos={pesos}", "modo=serve", "contexto=262144"]})
        ativo_vivo = estado_vivo["modelo_ativo"]
        dll_viva = f"{ativo_vivo['dll_pasta']}\\{ativo_vivo['dll']}"
        configuracao = {"vagas": 1, "manifesto_referencia": manifesto}
        dados["producoes"]["PERFILVIVO1"] = {
            "lado": "vagas1", "modelo": modelo,
            "configuracao": _gravar_json(self.pasta / "perfil-vivo-1.json", configuracao)}
        _gravar_json(caminho, dados)
        estado_arquivo = self.pasta / "troca.json"
        controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=estado_arquivo,
                                             executor=lambda *argumentos: None, habilitar_troca=True)
        ativo = controlador.perfil_ativo(estado_vivo)
        self.assertEqual((ativo["id"], ativo["catalogado"], ativo["producao"]), ("1x262144", False, None),
                         "com a DLL publicada, a produção sem motor_dll não se identifica como a viva")
        _gravar_json(self.pasta / "perfil-vivo-1.json", dict(configuracao, motor_dll=dll_viva))
        controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=estado_arquivo,
                                             executor=lambda *argumentos: None, habilitar_troca=True)
        ativo = controlador.perfil_ativo(estado_vivo)
        self.assertEqual((ativo["id"], ativo["catalogado"], ativo["producao"]), ("1x262144", True, "PERFILVIVO1"))
        self.assertTrue(fila.reservar_troca_modelo())
        controlador._motor_reservado = fila
        _gravar_json(estado_arquivo, {"em_andamento": True, "fase": "subindo_destino", "producao": "PERFILVIVO1",
                                      "rotulo": "chatperfilvivo1-volta",
                                      "atualizado_em": datetime.now(timezone.utc).isoformat()})
        troca = controlador.ler_estado_troca(modelo, ativo["id"], saudavel=True)
        self.assertEqual((troca["em_andamento"], troca["fase"], troca["perfil"]), (False, "concluido", "1x262144"))
        self.assertTrue(fila.reservar_troca_modelo())

    def test_partida_segue_a_politica_de_ociosidade_e_solta_a_trava(self) -> None:
        """A troca aberta na partida é liberada pela ociosidade: sessão ausente e trava da GPU solta."""
        motor = self.criar_lote(liberar_apos_ocioso_s=0.3)
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.iniciar_motor()["fase"], "ready")
        self.assertFalse(self.trava_livre())
        test_lote.esperar(lambda: motor.estado()["motor_real"]["sessao"] == "ausente")
        test_lote.esperar(self.trava_livre)
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)

    def test_partida_cede_a_troca_a_fila_da_GPU(self) -> None:
        """Com uma admissão `--GPU` esperando (sonda com motivo), o vigia fecha a troca da partida e solta a trava."""
        sinais = [None]
        motor = self.criar_lote(liberar_apos_ocioso_s=900.0, intervalo_cessao_s=60.0, sonda_fila=lambda: sinais[-1])
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        self.assertEqual(fila.iniciar_motor()["fase"], "ready")
        sinais.append("marca de espera de uma admissão --GPU (teste)")
        self.assertEqual(motor._ceder_se_preciso(), "marca de espera de uma admissão --GPU (teste)")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertTrue(self.trava_livre())

    def test_partida_com_a_fila_da_GPU_pedindo_fica_adiada(self) -> None:
        """Bancada pedida pela fila da GPU na partida: fase `deferred`, nenhuma troca e motor sem erro."""
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=lambda: "pedido manual da bancada (teste)")
        fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
        resultado = fila.iniciar_motor()
        self.assertEqual(resultado["fase"], "deferred")
        self.assertEqual(self.residente.trocas, [])
        self.assertNotEqual(motor.estado()["estado"], "erro")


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
    """`POST /api/motor/iniciar`: nada sobe sozinho; a partida vem da rota, com as guardas locais."""

    def montar(self, tmp: str, motor):
        """Servidor de teste com o motor dado.

        @param tmp pasta temporária. @param motor motor do contrato.
        @return tupla (servidor, registro, fio do serve_forever).
        @llmdoc Catálogo inexistente e troca desligada: só a partida importa aqui.
        """
        registro = Registro(os.path.join(tmp, "m.sqlite"))
        servidor = criar_servidor("127.0.0.1", 0, motor, registro, Rotas(), silencioso=True,
                                  controlador_modelos=ControladorTrocaModelo(
                                      caminho_catalogo=Path(tmp) / "nada.json",
                                      caminho_estado=Path(tmp) / "troca.json", habilitar_troca=False))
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
        registro.fechar()

    def test_sem_chamada_nada_sobe_e_a_rota_inicia(self) -> None:
        """Sem a rota, `partida_motor` fica None; a rota exige as guardas e responde `ready`."""
        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, MotorSimulado())
            _, estado = _requisitar(servidor, "GET", "/api/estado")
            self.assertIsNone(estado["partida_motor"])
            status, erro = _requisitar(servidor, "POST", "/api/motor/iniciar", {})
            self.assertEqual(status, 403)
            self.assertIn("X-Solicitacao-Local", erro["erro"])
            status, corpo = _requisitar(servidor, "POST", "/api/motor/iniciar", {}, {"X-Solicitacao-Local": "1"})
            self.assertEqual((status, corpo["partida_motor"]["fase"]), (200, "ready"))
            _, estado = _requisitar(servidor, "GET", "/api/estado")
            self.assertEqual(estado["partida_motor"]["fase"], "ready")

    def test_rota_durante_a_troca_responde_503(self) -> None:
        """Com a fila reservada para uma troca, a partida responde 503 `switch_in_progress`."""
        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, MotorSimulado())
            self.assertTrue(servidor.motor.reservar_troca_modelo())
            status, corpo = _requisitar(servidor, "POST", "/api/motor/iniciar", {}, {"X-Solicitacao-Local": "1"})
            self.assertEqual((status, corpo["partida_motor"]["fase"]), (503, "switch_in_progress"))

    def test_rota_com_falha_do_motor_responde_500(self) -> None:
        """Abertura que falha é erro real: 500 com a mensagem."""
        class MotorQueFalha(MotorSimulado):
            def iniciar_motor(self):
                return {"fase": "failed", "erro": "engine start: OSError: no residente"}

        with tempfile.TemporaryDirectory() as tmp:
            servidor = self.montar(tmp, MotorQueFalha())
            status, corpo = _requisitar(servidor, "POST", "/api/motor/iniciar", {}, {"X-Solicitacao-Local": "1"})
            self.assertEqual(status, 500)
            self.assertIn("no residente", corpo["erro"])


class TestesReconciliacaoEDica(unittest.TestCase):
    """Reconciliação com o catálogo degradado (A2) e dica que prefere um perfil trocável (A3)."""

    def test_reserva_nao_cai_com_o_catalogo_sem_o_perfil(self) -> None:
        """Troca de perfil pedida: mesmo sem o perfil no catálogo, só o perfil vivo novo conclui a troca."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            motor = _MotorPerfilFalso()
            fila = FilaMultiplexada(motor, test_lote.RegistroMemoria())
            controlador = ControladorTrocaModelo(caminho_catalogo=montar_catalogo(pasta),
                                                 caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            status, _ = controlador.solicitar_troca({"modelo": QWEN4, "perfil": "2x262144"}, fila)
            self.assertEqual(status, 202)
            controlador._cache_perfis = (None, 0.0, {})
            troca = controlador.ler_estado_troca(QWEN4, "4x131072", saudavel=True)
            self.assertTrue(troca["em_andamento"])
            self.assertEqual(troca["perfil"], "2x262144")
            self.assertFalse(fila.reservar_troca_modelo())
            troca = controlador.ler_estado_troca(QWEN4, "2x262144", saudavel=True)
            self.assertEqual((troca["em_andamento"], troca["fase"]), (False, "concluido"))
            self.assertTrue(fila.reservar_troca_modelo())

    def test_leitura_vazia_nunca_entra_no_cache(self) -> None:
        """Leitura sem `producoes.json`: nunca vira cache bom; o `somente_cache` só tenta de novo após VALIDADE_PERFIS_S.

        @return None.
        @llmdoc Dentro do intervalo a chamada só do cache devolve vazio sem ler o disco (o catálogo recém-gravado não
                aparece); recuado o instante da tentativa que falhou, a chamada seguinte lê e acha o catálogo.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = pasta / "producoes.json"
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 habilitar_troca=False)
            self.assertEqual(controlador.perfil_ativo(_MotorPerfilFalso().estado(), somente_cache=True)["catalogado"],
                             False)
            self.assertIsNone(controlador._cache_perfis)
            self.assertIsNotNone(controlador._leitura_vazia)
            montar_catalogo(pasta)
            self.assertFalse(controlador.perfil_ativo(_MotorPerfilFalso().estado(), somente_cache=True)["catalogado"])
            instante, vazio = controlador._leitura_vazia
            controlador._leitura_vazia = (instante - catalogo_modelos.VALIDADE_PERFIS_S - 1, vazio)
            self.assertTrue(controlador.perfil_ativo(_MotorPerfilFalso().estado(), somente_cache=True)["catalogado"])
            self.assertIsNotNone(controlador._cache_perfis)
            self.assertIsNone(controlador._leitura_vazia)

    def test_dica_prefere_o_perfil_trocavel_que_cabe(self) -> None:
        """Com um perfil de 1 vaga não trocável menor e um trocável maior que cabem, a dica aponta o trocável.

        @return None.
        @llmdoc O 1×524288 (lado `producao`) cabe com contexto menor, mas não troca; o 1×1048576 passa a `vagas1` e é o
                apontado. Os dois respeitam a regra do contexto (1 vaga, até o `max_position_embeddings` do Qwen4).
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = montar_catalogo(pasta)
            dados = json.loads(caminho.read_text(encoding="utf-8"))
            dados["producoes"]["QWEN435BA3B1M"]["lado"] = "vagas1"
            dados["producoes"]["QWEN435BA3B512K"] = {
                "lado": "producao", "modelo": QWEN4,
                "configuracao": configuracao_uma_vaga(pasta / "qwen4-512k.json", 524288, pasta_pesos(pasta, "qwen4"))}
            _gravar_json(caminho, dados)
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 habilitar_troca=False)
            controlador.listar_modelos(_MotorPerfilFalso().estado())
            dica = controlador.dica_contexto(_MotorPerfilFalso().estado(), 300000)
            self.assertIn("The profile 1 slot × 1,048,576 tokens of the same model fits: choose it", dica)
            self.assertIn("\"perfil\": \"1x1048576\"", dica)

    def test_dica_aponta_outro_modelo_quando_nenhum_perfil_do_mesmo_cabe(self) -> None:
        """Sem perfil trocável do Qwen4 que caiba, a dica cita o de outro modelo, preferindo a mesma família.

        @return None.
        @llmdoc Sem o 2×262144 do Qwen4, um pedido de 200.000 só cabe no 1×1048576 dele, que não troca (lado
                `producao`): o Flash-Next 1×262144 cabe com contexto menor, mas o Qwen4-fast 1×1048576 é da mesma
                família e vence. Com 2.000.000, acima do maior perfil possível (o `max_position_embeddings` do Qwen4),
                nenhum perfil cabe.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = montar_catalogo(pasta)
            dados = json.loads(caminho.read_text(encoding="utf-8"))
            del dados["producoes"]["QWEN435BA3B2"]
            dados["producoes"]["QWEN435BA3BFAST1M"] = {
                "lado": "vagas1", "modelo": "Qwen4-35B-A3B-fast",
                "configuracao": configuracao_uma_vaga(pasta / "qwen4-fast-1m.json", 1048576,
                                                      pasta_pesos(pasta, "qwen4"), gdn=3)}
            _gravar_json(caminho, dados)
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 habilitar_troca=False)
            controlador.listar_modelos(_MotorPerfilFalso().estado())
            dica = controlador.dica_contexto(_MotorPerfilFalso().estado(), 200000)
            self.assertIn("The profile 1 slot × 1,048,576 tokens of the same model fits, but it cannot be switched", dica)
            self.assertIn("The profile 1 slot × 1,048,576 tokens of the model Qwen4-35B-A3B-fast fits", dica)
            self.assertIn("{\"modelo\": \"Qwen4-35B-A3B-fast\", \"perfil\": \"1x1048576\"}", dica)
            dica = controlador.dica_contexto(_MotorPerfilFalso().estado(), 2000000)
            self.assertIn("No other profile of Qwen4-35B-A3B fits it; the largest is 1 slot × 1,048,576 tokens.", dica)
            self.assertIn("No registered profile of any other model fits it either", dica)

    def test_dica_no_empate_de_contexto_prefere_mais_vagas_e_ve_outro_modelo_com_perfil_travado(self) -> None:
        """A1: 2×262144 antes de 1×262144 (mesmo modelo e outro modelo). A2: perfil travado não esconde outro modelo.

        @return None.
        @llmdoc O Qwen4 ganha um 1×262144 `vagas1` (cadastrado antes do 2×262144 na ordem do catálogo) e o Qwen4-fast um
                2×262144 e um 1×262144; um perfil em prova (`lote2-em-prova`) do Qwen4 aparece com `em_prova` e recusa
                a troca com 501.
        """
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            caminho = montar_catalogo(pasta)
            dados = json.loads(caminho.read_text(encoding="utf-8"))

            pesos_qwen4 = pasta_pesos(pasta, "qwen4")

            def uma(nome: str, contexto: int, gdn: int = 0) -> str:
                argumentos = ["h.exe", "h.hsaco", f"pesos={pesos_qwen4}", f"contexto={contexto}"]
                if gdn:
                    argumentos.append(f"gdn_mxfp4={gdn}")
                manifesto = _gravar_json(pasta / f"m-{nome}", {"argumentos_HOST": argumentos})
                return _gravar_json(pasta / nome, {"vagas": 1, "manifesto_referencia": manifesto})

            def lote(nome: str, vagas: int, contexto: int, gdn: int = 0) -> str:
                return configuracao_lote(pasta / nome, vagas, contexto, pesos_qwen4, gdn)

            dados["producoes"]["QWEN435BA3B1"] = {"lado": "vagas1", "modelo": QWEN4,
                                                  "configuracao": uma("q4-1.json", 262144)}
            dados["producoes"]["QWEN435BA3BFASTB1"] = {"lado": "vagas1", "modelo": "Qwen4-35B-A3B-fast",
                                                       "configuracao": uma("q4f-1.json", 262144, gdn=3)}
            dados["producoes"]["QWEN435BA3BFASTB2"] = {"lado": "lote2", "modelo": "Qwen4-35B-A3B-fast",
                                                       "configuracao": lote("q4f-2.json", 2, 262144, gdn=3)}
            dados["producoes"]["QWEN435BA3BP"] = {"lado": "lote2-em-prova", "modelo": QWEN4,
                                                  "configuracao": lote("q4-p.json", 2, 65536)}
            _gravar_json(caminho, dados)
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            estado = _MotorPerfilFalso().estado()
            controlador.listar_modelos(estado)
            dica = controlador.dica_contexto(estado, 200000)
            self.assertIn("The profile 2 slots × 262,144 tokens of the same model fits", dica)
            self.assertIn("\"perfil\": \"2x262144\"", dica)

            dados["producoes"].pop("QWEN435BA3B2")
            dados["producoes"].pop("QWEN435BA3B1")
            _gravar_json(caminho, dados)
            controlador = ControladorTrocaModelo(caminho_catalogo=caminho, caminho_estado=pasta / "troca.json",
                                                 executor=lambda *argumentos: None, habilitar_troca=True)
            controlador.listar_modelos(estado)
            dica = controlador.dica_contexto(estado, 200000)
            self.assertIn("1 slot × 1,048,576 tokens of the same model fits, but it cannot be switched", dica)
            self.assertIn("The profile 2 slots × 262,144 tokens of the model Qwen4-35B-A3B-fast fits", dica)
            self.assertIn("{\"modelo\": \"Qwen4-35B-A3B-fast\", \"perfil\": \"2x262144\"}", dica)

            prova = next(p for p in controlador.perfis_do_modelo(QWEN4) if p["producao"] == "QWEN435BA3BP")
            self.assertEqual((prova["trocavel"], prova["em_prova"]), (False, True))
            with self.assertRaises(catalogo_modelos.ErroTrocaModelo) as recusa:
                controlador.solicitar_troca({"modelo": QWEN4, "perfil": "2x65536"}, estado)
            self.assertEqual(recusa.exception.status, 501)
            self.assertIn("still under physical validation on the GPU", recusa.exception.mensagem)


if __name__ == "__main__":
    unittest.main()
