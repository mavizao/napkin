"""Testes em CPU para identificação do modelo ativo e extração de anexos (texto, código e PDF).

Responsabilidades:
- Verificar `identificar_modelo_ativo` contra os checkpoints reais (`Qwen3.8-Flash-Next` e `Qwen4-35B-A3B`)
  e casos de fallback/sobrescrita explícita; e `id_modelo_ativo` propagando o erro da leitura do motor.
- Validar `POST /api/anexos/extrair` em servidor HTTP real em porta efêmera: texto UTF-8, código-fonte,
  PDF válido (multi-página), truncamento transparente, rejeição de binários (415), PDF inválido/vazio (422)
  e JSON/base64 malformado (400).
- Validar exposição de `modelo_nome` e `modelo_ativo` em `GET /api/estado` e `GET /v1/models`.

@package testes.test_modelo_anexos
@llmdoc Roda 100% em CPU, compatível tanto com WSL quanto com Windows Python `-I -B` (com `pypdf`).
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from napkin.server.metricas.registro import Registro
from napkin.server.motor.real import detectar_modo_gdn_mxfp4, identificar_modelo_ativo
from napkin.server.nucleo import anexos
from napkin.server.nucleo.catalogo_modelos import (
    CHAVE_PRODUCAO_PADRAO,
    ControladorTrocaModelo,
    id_modelo_ativo,
    modo_gdn_mxfp4_do_estado,
)

PADROES_TESTE = {"Qwen3.8-Flash-Next": "B41439RMP17", "Qwen3.8-Flash-Next-fast": "B41439RMP17FAST",
                 "Qwen4-35B-A3B": "QWEN435BA3B", "Qwen4-35B-A3B-fast": "QWEN435BA3BFAST"}
"""Produção padrão de cada modelo nos catálogos temporários (a chave CHAVE_PRODUCAO_PADRAO do `producoes.json`)."""
PRODUCOES_TESTE = {"B41439RMP17": ("flash", 0, "B73-J3", 65536),
                   "B41439RMP17FAST": ("flash", 1, "B73-J3-FAST", 65536),
                   "QWEN435BA3B": ("qwen4", 0, "QWEN4-35B-A3B", 131072),
                   "QWEN435BA3BFAST": ("qwen4", 3, "QWEN4-35B-A3B-FAST", 131072)}
"""Família dos pesos, `gdn_mxfp4=`, berço e contexto por vaga de cada produção dos catálogos temporários."""
from napkin.server.nucleo.fila import ErroTrocaModeloEmAndamento, FilaMultiplexada
from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor
from napkin.server.tradutores import openai as tradutor_openai
from test_perfil_vagas import configuracao_lote, pasta_pesos


def _gerar_pdf_minimo(paginas_texto: list[str]) -> bytes:
    """Monta um PDF 1.4 válido em memória com uma ou mais páginas contendo texto literal.

    @param paginas_texto Lista de textos (ASCII/Latin-1) de cada página.
    @return Bytes de um arquivo PDF completo com tabela xref válida.
    @llmdoc Independente de bibliotecas externas para funcionar em qualquer ambiente de teste.
    """
    objetos: list[bytes] = []
    n_pags = len(paginas_texto)
    # 1: Catalog, 2: Pages, 3: Font, depois pares (Page, Content) por página.
    ids_paginas = [4 + 2 * i for i in range(n_pags)]
    objetos.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in ids_paginas).encode("ascii")
    objetos.append(b"2 0 obj\n<< /Type /Pages /Kids [" + kids + b"] /Count " + str(n_pags).encode("ascii") + b" >>\nendobj\n")
    objetos.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for idx, texto in enumerate(paginas_texto):
        id_pag = 4 + 2 * idx
        id_cont = id_pag + 1
        escapado = texto.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escapado}) Tj ET\n".encode("latin-1")
        pag = (
            f"{id_pag} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {id_cont} 0 R >>\nendobj\n"
        ).encode("ascii")
        cont = (
            f"{id_cont} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )
        objetos.append(pag)
        objetos.append(cont)

    saida = bytearray(b"%PDF-1.4\n")
    deslocamentos = [0]
    for obj in objetos:
        deslocamentos.append(len(saida))
        saida.extend(obj)
    pos_xref = len(saida)
    saida.extend(f"xref\n0 {len(deslocamentos)}\n".encode("ascii"))
    saida.extend(b"0000000000 65535 f \n")
    for off in deslocamentos[1:]:
        saida.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    saida.extend(
        f"trailer\n<< /Size {len(deslocamentos)} /Root 1 0 R >>\nstartxref\n{pos_xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(saida)


class _MotorModeloFalso:
    """Motor dublê que devolve metadados configuráveis de modelo ativo em `estado()`.

    @llmdoc Evita tocar GPU ou residente nos testes do servidor HTTP.
    """

    capacidade = 4

    def __init__(self, modelo_ativo: dict) -> None:
        """Guarda os metadados de modelo simulados.

        @param modelo_ativo Dicionário retornado em `estado()["modelo_ativo"]`.
        @return None
        @llmdoc Usado nos testes de `/api/estado`, `/api/modelos`, `/api/modelo/trocar` e `/v1/models`.
        """
        self._modelo_ativo = modelo_ativo
        self.situacao = "ocioso"
        self.fila_externa = 0
        self.req_atual = None

    def estado(self) -> dict:
        """Retorna estado configurável com ID real de modelo (nunca `mk395`).

        @return Dicionário compatível com `/api/estado`.
        @llmdoc Permite testar recusa 409 durante geração ativa e troca bem-sucedida quando ocioso.
        """
        return {
            "estado": self.situacao,
            "fila": self.fila_externa,
            "contexto_usado": 0,
            "contexto_max": 65536,
            "modelo": self._modelo_ativo["nome"],
            "modelo_nome": self._modelo_ativo["nome"],
            "modelo_ativo": dict(self._modelo_ativo),
            "requisicao_atual": self.req_atual,
        }


class TestIdentificacaoModelo(unittest.TestCase):
    """Confere detecção automática de Flash-Next e Qwen4-35B-A3B pelo config.json."""

    def test_detectar_flash_next_e_qwen4_por_config_json(self) -> None:
        """Identifica corretamente ambos os modelos a partir do `config.json`."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta_fn = Path(tmp) / "pesos"
            pasta_fn.mkdir()
            (pasta_fn / "config.json").write_text(json.dumps({
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 48, "hidden_size": 2560, "num_experts": 512,
                                "num_experts_per_tok": 10, "hc_lowrank": 320},
            }), encoding="utf-8")
            info_fn = identificar_modelo_ativo(str(pasta_fn), r"C:\mk395\build\RMP16\mk395_motor.dll",
                                               "lote", 4, 65536, "NPU_entrada")
            self.assertEqual(info_fn["id"], "Qwen3.8-Flash-Next")
            self.assertEqual(info_fn["nome"], "Qwen3.8-Flash-Next")
            self.assertEqual(info_fn["familia_ui"], "qwen3.8-flash-next")
            self.assertEqual((info_fn["camadas"], info_fn["oculto"], info_fn["especialistas"]), (48, 2560, 512))
            self.assertEqual((info_fn["dll_pasta"], info_fn["dll"]), ("RMP16", "mk395_motor.dll"))

            pasta_q4 = Path(tmp) / "pesos-qwen4-35b-a3b"
            pasta_q4.mkdir()
            (pasta_q4 / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256,
                                "num_experts_per_tok": 8, "hc_lowrank": 256},
            }), encoding="utf-8")
            info_q4 = identificar_modelo_ativo(str(pasta_q4), r"C:\mk395\build\QWEN4-35B-A3B-20261208\mk395_motor.dll",
                                               "lote", 4, 65536, "NPU_entrada")
            self.assertEqual(info_q4["id"], "Qwen4-35B-A3B")
            self.assertEqual(info_q4["nome"], "Qwen4-35B-A3B")
            self.assertEqual(info_q4["familia_ui"], "qwen4-35b-a3b")
            self.assertEqual((info_q4["camadas"], info_q4["oculto"], info_q4["especialistas"]), (40, 2048, 256))
            self.assertFalse(info_q4["gdn_mxfp4"])
            self.assertEqual(info_q4["gdn_mxfp4_modo"], 0)

            info_fn_fast = identificar_modelo_ativo(str(pasta_fn), r"C:\mk395\build\FAST\mk395_motor.dll",
                                                    "lote", 4, 65536, "NPU_entrada", gdn_mxfp4_modo=1)
            self.assertEqual(info_fn_fast["id"], "Qwen3.8-Flash-Next-fast")
            self.assertEqual(info_fn_fast["nome"], "Qwen3.8-Flash-Next-fast")
            self.assertEqual(info_fn_fast["familia_ui"], "qwen3.8-flash-next")
            self.assertTrue(info_fn_fast["gdn_mxfp4"])
            self.assertEqual(info_fn_fast["gdn_mxfp4_modo"], 1)

            info_q4_fast = identificar_modelo_ativo(str(pasta_q4), r"C:\mk395\build\FAST\mk395_motor.dll",
                                                    "lote", 4, 131072, "NPU_entrada", gdn_mxfp4_modo=3)
            self.assertEqual(info_q4_fast["id"], "Qwen4-35B-A3B-fast")
            self.assertEqual(info_q4_fast["nome"], "Qwen4-35B-A3B-fast")
            self.assertEqual(info_q4_fast["familia_ui"], "qwen4-35b-a3b")
            self.assertTrue(info_q4_fast["gdn_mxfp4"])
            self.assertEqual(info_q4_fast["gdn_mxfp4_modo"], 3)

            self.assertEqual(detectar_modo_gdn_mxfp4({"ambiente_diagnostico": {"MK395_GDN_MXFP4": "3"}}, []), 3)
            self.assertEqual(detectar_modo_gdn_mxfp4({"ambiente_diagnostico": {}}, ["gdn_mxfp4=1"]), 1)
            self.assertEqual(detectar_modo_gdn_mxfp4({}, []), 0)

    def test_id_modelo_ativo_propaga_erro_da_leitura(self) -> None:
        """Erro de `metadados_modelo()` ou `estado()` sobe; o ID nunca vira o modelo padrão por causa de uma falha.

        @return None
        @llmdoc O `gdn_mxfp4_modo` inválido levanta ValueError no `_completar_modelo` da fila; aqui o motor falso
                levanta direto nos dois caminhos de leitura.
        """
        class ComMetadados:
            """Motor falso cujo `metadados_modelo` falha."""

            def metadados_modelo(self):
                """Leitura que falha.

                @return Nunca retorna.
                @throws ValueError sempre.
                @llmdoc Imita o `gdn_mxfp4_modo` inválido.
                """
                raise ValueError("gdn_mxfp4_modo inválido")

        class SoEstado:
            """Motor falso sem `metadados_modelo`, cujo `estado` falha."""

            def estado(self):
                """Leitura que falha.

                @return Nunca retorna.
                @throws RuntimeError sempre.
                @llmdoc Caminho dos motores sem `metadados_modelo`.
                """
                raise RuntimeError("estado indisponível")

        with self.assertRaisesRegex(ValueError, "gdn_mxfp4_modo"):
            id_modelo_ativo(ComMetadados())
        with self.assertRaisesRegex(RuntimeError, "estado indisponível"):
            id_modelo_ativo(SoEstado())

    def test_detectar_checkpoints_reais_no_disco_se_presentes(self) -> None:
        """Confere detecção direta nos diretórios reais `C:\\mk395\\pesos*` quando acessíveis."""
        fn_ok = Path(r"C:\mk395\pesos\config.json") if os.name == "nt" else Path("/mnt/c/mk395/pesos/config.json")
        q4_ok = (Path(r"C:\mk395\pesos-qwen4-35b-a3b\config.json") if os.name == "nt"
                 else Path("/mnt/c/mk395/pesos-qwen4-35b-a3b/config.json"))
        if fn_ok.is_file():
            res = identificar_modelo_ativo(r"C:\mk395\pesos", None, "lote", 4, 65536)
            self.assertEqual(res["nome"], "Qwen3.8-Flash-Next")
        if q4_ok.is_file():
            res = identificar_modelo_ativo(r"C:\mk395\pesos-qwen4-35b-a3b", None, "lote", 4, 65536)
            self.assertEqual(res["nome"], "Qwen4-35B-A3B")


class TestExtracaoAnexosHTTP(unittest.TestCase):
    """Valida `/api/anexos/extrair`, `/api/estado` e `/v1/models` em servidor HTTP real."""

    def setUp(self) -> None:
        """Sobe o servidor HTTP em porta efêmera para os testes de rota."""
        self.tmp = tempfile.TemporaryDirectory()
        self.registro = Registro(os.path.join(self.tmp.name, "m.sqlite"))
        self.rotas = Rotas()
        tradutor_openai.registrar_rotas(self.rotas)
        self.motor = _MotorModeloFalso({
            "id": "Qwen4-35B-A3B",
            "nome": "Qwen4-35B-A3B",
            "familia_ui": "qwen4-35b-a3b",
            "camadas": 40,
            "oculto": 2048,
            "especialistas": 256,
            "top_k": 8,
            "vagas": 4,
            "contexto_max": 65536,
        })
        self.catalogo_path = Path(self.tmp.name) / "producoes.json"
        self.catalogo_path.write_text(json.dumps({
            CHAVE_PRODUCAO_PADRAO: PADROES_TESTE,
            "producoes": self._producoes(("B41439RMP17", "B41439RMP17FAST", "QWEN435BA3B", "QWEN435BA3BFAST")),
        }), encoding="utf-8")
        self.estado_troca_path = Path(self.tmp.name) / "troca-modelo-estado.json"
        self.trocas_disparadas: list[tuple[str, str]] = []
        self.controlador = ControladorTrocaModelo(
            caminho_catalogo=self.catalogo_path,
            caminho_estado=self.estado_troca_path,
            executor=lambda entrada, rotulo, pasta, estado_arq: self.trocas_disparadas.append((entrada["producao"], rotulo)),
            habilitar_troca=True,
        )
        self.servidor = criar_servidor(
            "127.0.0.1", 0, self.motor, self.registro, self.rotas, silencioso=True,
            controlador_modelos=self.controlador,
        )
        self.porta = self.servidor.server_address[1]
        self.thread = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        self.thread.start()

    def _producoes(self, codigos: tuple[str, ...]) -> dict:
        """Entradas de `producoes` com configuração de lote de 4 vagas cujo modelo sai dos arquivos.

        @param codigos produções a cadastrar, entre as de PRODUCOES_TESTE.
        @return dict {código: entrada com `lado`, `berco` e `configuracao`}.
        @llmdoc O servidor tira o modelo de cada produção padrão da configuração dela (pasta de pesos com
                `config.json` e `gdn_mxfp4=`), por isso cada uma aponta uma pasta de pesos falsa da família.
        """
        pasta = Path(self.tmp.name)
        saida = {}
        for codigo in codigos:
            familia, gdn, berco, contexto = PRODUCOES_TESTE[codigo]
            saida[codigo] = {"lado": "lote4", "berco": berco, "configuracao": configuracao_lote(
                pasta / f"{codigo}.json", 4, contexto, pasta_pesos(pasta, familia), gdn)}
        return saida

    def tearDown(self) -> None:
        """Encerra o servidor de teste e limpa o diretório temporário."""
        self.servidor.shutdown()
        self.servidor.server_close()
        self.thread.join(timeout=5)
        self.registro.fechar()
        self.tmp.cleanup()

    def _requisitar(self, metodo: str, caminho: str, corpo: dict | None = None,
                    cabecalhos_extra: dict | None = None) -> tuple[int, dict]:
        """Executa uma chamada HTTP JSON ao servidor efêmero."""
        con = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        dados = json.dumps(corpo).encode("utf-8") if corpo is not None else None
        cab = {"Content-Type": "application/json"} if dados is not None else {}
        if cabecalhos_extra:
            cab.update(cabecalhos_extra)
        con.request(metodo, caminho, body=dados, headers=cab)
        resp = con.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        con.close()
        return resp.status, payload

    def test_estado_e_models_expoem_modelo_ativo(self) -> None:
        """`/api/estado`, `/api/modelos` e `/v1/models` expõem os IDs reais do Qwen (sem `mk395`)."""
        status, dados = self._requisitar("GET", "/api/estado")
        self.assertEqual(status, 200)
        self.assertEqual(dados["modelo"], "Qwen4-35B-A3B")
        self.assertEqual(dados["modelo_nome"], "Qwen4-35B-A3B")
        self.assertEqual(dados["modelo_ativo"]["id"], "Qwen4-35B-A3B")

        status_m, modelos = self._requisitar("GET", "/v1/models")
        self.assertEqual(status_m, 200)
        ids = [item["id"] for item in modelos["data"]]
        self.assertEqual(
            ids,
            ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next-fast", "Qwen4-35B-A3B-fast"],
        )
        self.assertNotIn("mk395", ids)
        self.assertTrue(modelos["data"][0]["ativo"])
        self.assertEqual(modelos["data"][0]["producao"], "QWEN435BA3B")
        self.assertEqual(modelos["data"][0]["gdn_mxfp4_modo"], 0)
        self.assertFalse(modelos["data"][1]["ativo"])
        self.assertEqual(modelos["data"][1]["producao"], "B41439RMP17")
        self.assertEqual(modelos["data"][2]["producao"], "B41439RMP17FAST")
        self.assertEqual(modelos["data"][2]["gdn_mxfp4_modo"], 1)
        self.assertEqual(modelos["data"][3]["producao"], "QWEN435BA3BFAST")
        self.assertEqual(modelos["data"][3]["gdn_mxfp4_modo"], 3)

        st_cat, cat = self._requisitar("GET", "/api/modelos")
        self.assertEqual(st_cat, 200)
        self.assertEqual(cat["modelo_ativo"], "Qwen4-35B-A3B")
        self.assertTrue(cat["troca_habilitada"])
        self.assertEqual(
            [m["id"] for m in cat["modelos"]],
            ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next-fast", "Qwen4-35B-A3B-fast"],
        )

    def test_troca_modelo_rotas_e_guardas(self) -> None:
        """Valida `POST /api/modelo/trocar` (anti-CSRF 403, 200 já ativo, 400 inválido, 409 ocupado/concorrente, 202 aceito)."""
        cab_local = {"X-Solicitacao-Local": "1"}
        st_csrf, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"})
        self.assertEqual(st_csrf, 403)
        st_origem, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"},
                                        {"X-Solicitacao-Local": "1", "Origin": "https://exemplo.invalid"})
        self.assertEqual(st_origem, 403)

        st_inv, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "mk395"}, cab_local)
        self.assertEqual(st_inv, 400)

        st_ja, corpo_ja = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen4-35B-A3B"}, cab_local)
        self.assertEqual(st_ja, 200)
        self.assertTrue(corpo_ja["ja_ativo"])
        self.assertEqual(self.trocas_disparadas, [])

        self.motor.situacao = "gerando"
        st_oc, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"}, cab_local)
        self.assertEqual(st_oc, 409)
        self.motor.situacao = "ocioso"

        st_ok, corpo_ok = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"}, cab_local)
        self.assertEqual(st_ok, 202)
        self.assertTrue(corpo_ok["aceito"])
        self.assertEqual(corpo_ok["producao"], "B41439RMP17")
        self.assertEqual(len(self.trocas_disparadas), 1)
        self.assertEqual(self.trocas_disparadas[0][0], "B41439RMP17")

        st_dup, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"}, cab_local)
        self.assertEqual(st_dup, 409)

        st_tr, tr = self._requisitar("GET", "/api/modelo/troca")
        self.assertEqual(st_tr, 200)
        self.assertTrue(tr["em_andamento"])
        self.assertEqual(tr["modelo"], "Qwen3.8-Flash-Next")

        # Ao subir o novo modelo, o estado reconcilia automaticamente para concluído.
        self.motor._modelo_ativo = {"id": "Qwen3.8-Flash-Next", "nome": "Qwen3.8-Flash-Next", "gdn_mxfp4_modo": 0}
        st_tr2, tr2 = self._requisitar("GET", "/api/modelo/troca")
        self.assertEqual(st_tr2, 200)
        self.assertFalse(tr2["em_andamento"])
        self.assertEqual(tr2["fase"], "concluido")

        # Troca para a variante -fast do mesmo modelo (modo 0 -> modo 1) deve disparar B41439RMP17FAST.
        st_fast, corpo_fast = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next-fast"}, cab_local)
        self.assertEqual(st_fast, 202)
        self.assertEqual(corpo_fast["producao"], "B41439RMP17FAST")
        self.assertEqual(corpo_fast["gdn_mxfp4_modo"], 1)

        # Reconcilia ao subir o -fast (modo 1), depois troca para Qwen4-35B-A3B-fast (modo 3).
        self.motor._modelo_ativo = {
            "id": "Qwen3.8-Flash-Next-fast", "nome": "Qwen3.8-Flash-Next-fast",
            "gdn_mxfp4": True, "gdn_mxfp4_modo": 1,
        }
        st_q4f, corpo_q4f = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen4-35B-A3B-fast"}, cab_local)
        self.assertEqual(st_q4f, 202)
        self.assertEqual(corpo_q4f["producao"], "QWEN435BA3BFAST")
        self.assertEqual(corpo_q4f["gdn_mxfp4_modo"], 3)

        # Sem produções -fast cadastradas em producoes.json, elas ficam indisponíveis e recusam troca com 400.
        self.estado_troca_path.unlink(missing_ok=True)
        self.catalogo_path.write_text(json.dumps({
            CHAVE_PRODUCAO_PADRAO: PADROES_TESTE,
            "producoes": self._producoes(("B41439RMP17", "QWEN435BA3B")),
        }), encoding="utf-8")
        self.motor._modelo_ativo = {"id": "Qwen3.8-Flash-Next", "nome": "Qwen3.8-Flash-Next", "gdn_mxfp4_modo": 0}
        st_cat_sem_fast, cat_sem_fast = self._requisitar("GET", "/api/modelos")
        self.assertEqual(st_cat_sem_fast, 200)
        por_id = {m["id"]: m for m in cat_sem_fast["modelos"]}
        self.assertTrue(por_id["Qwen3.8-Flash-Next"]["disponivel"])
        self.assertTrue(por_id["Qwen4-35B-A3B"]["disponivel"])
        self.assertFalse(por_id["Qwen3.8-Flash-Next-fast"]["disponivel"])
        self.assertFalse(por_id["Qwen4-35B-A3B-fast"]["disponivel"])
        st_indisp, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen4-35B-A3B-fast"}, cab_local)
        self.assertEqual(st_indisp, 400)

    def test_extrair_codigo_e_texto_utf8(self) -> None:
        """Extrai texto UTF-8 e código-fonte com classificação e linguagem corretas."""
        codigo = "def soma(a, b):\n    # soma simples com acento: ação\n    return a + b\n"
        status, res = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "pasta/exemplo.py",
            "tipo_mime": "text/x-python",
            "conteudo_base64": base64.b64encode(codigo.encode("utf-8")).decode("ascii"),
        })
        self.assertEqual(status, 200)
        self.assertEqual(res["nome"], "exemplo.py")
        self.assertEqual(res["categoria"], "codigo")
        self.assertEqual(res["linguagem"], "python")
        self.assertEqual(res["texto"], codigo)
        self.assertFalse(res["truncado"])

    def test_extrair_pdf_multipagina(self) -> None:
        """Extrai texto de PDF multi-página com marcação de páginas."""
        pdf = _gerar_pdf_minimo(["Primeira pagina do relatorio MK395", "Segunda pagina com conclusao"])
        status, res = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "relatorio.pdf",
            "tipo_mime": "application/pdf",
            "conteudo_base64": base64.b64encode(pdf).decode("ascii"),
        })
        self.assertEqual(status, 200)
        self.assertEqual(res["categoria"], "pdf")
        self.assertEqual(res["paginas"], 2)
        self.assertIn("Primeira pagina do relatorio MK395", res["texto"])
        self.assertIn("Segunda pagina com conclusao", res["texto"])
        self.assertIn("--- Page 1 ---", res["texto"])
        self.assertIn("--- Page 2 ---", res["texto"])

    def test_recusas_explicitas_binario_pdf_invalido_e_vazio(self) -> None:
        """Recusa arquivos binários (415), PDF inválido (422), PDF sem texto (422) e base64 inválido (400)."""
        st_bin, err_bin = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "foto.png",
            "conteudo_base64": base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00").decode("ascii"),
        })
        self.assertEqual(st_bin, 415)
        self.assertIn("erro", err_bin)

        st_nul, _ = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "disfarcado.txt",
            "conteudo_base64": base64.b64encode(b"abc\x00def").decode("ascii"),
        })
        self.assertEqual(st_nul, 415)

        st_pdf_falso, _ = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "falso.pdf",
            "conteudo_base64": base64.b64encode(b"nao sou um pdf").decode("ascii"),
        })
        self.assertEqual(st_pdf_falso, 422)

        st_pdf_vazio, _ = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "vazio.pdf",
            "conteudo_base64": base64.b64encode(_gerar_pdf_minimo(["   "])).decode("ascii"),
        })
        self.assertEqual(st_pdf_vazio, 422)

        st_b64, _ = self._requisitar("POST", "/api/anexos/extrair", {
            "nome": "a.txt",
            "conteudo_base64": "!!!base64_invalido!!!",
        })
        self.assertEqual(st_b64, 400)

    def test_truncamento_explicito(self) -> None:
        """Sinaliza `truncado=True` e `caracteres_originais` quando o texto ultrapassa o limite."""
        grande = "a" * (anexos.LIMITE_TEXTO_CARACTERES + 500)
        res = anexos.extrair_anexo({
            "nome": "grande.txt",
            "conteudo_base64": base64.b64encode(grande.encode("utf-8")).decode("ascii"),
        })
        self.assertTrue(res["truncado"])
        self.assertEqual(res["caracteres"], anexos.LIMITE_TEXTO_CARACTERES)
        self.assertEqual(res["caracteres_originais"], anexos.LIMITE_TEXTO_CARACTERES + 500)

    def test_a2_nome_explicito_nao_quebra_catalogo_nem_reconciliacao(self) -> None:
        """A2: `modelo_nome` customizado preserva `modelo_ativo.id`, `ja_ativo` e reconciliação de troca."""
        cab_local = {"X-Solicitacao-Local": "1"}
        self.motor._modelo_ativo = {
            "id": "Qwen3.8-Flash-Next-fast",
            "nome": "Meu Qwen Custom",
            "familia_ui": "qwen3.8-flash-next",
            "gdn_mxfp4": True,
            "gdn_mxfp4_modo": 1,
        }
        estado_com_alias = {
            "estado": "ocioso",
            "modelo": "Meu Qwen Custom",
            "modelo_nome": "Meu Qwen Custom",
            "modelo_ativo": dict(self.motor._modelo_ativo),
        }
        self.assertEqual(id_modelo_ativo(estado_com_alias), "Qwen3.8-Flash-Next-fast")
        st_cat, cat = self._requisitar("GET", "/api/modelos")
        self.assertEqual(st_cat, 200)
        self.assertEqual(cat["modelo_ativo"], "Qwen3.8-Flash-Next-fast")
        self.assertEqual(len(cat["modelos"]), 4)
        self.assertTrue(cat["modelos"][0]["ativo"])
        self.assertEqual(cat["modelos"][0]["id"], "Qwen3.8-Flash-Next-fast")

        st_ja, corpo_ja = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next-fast"}, cab_local)
        self.assertEqual(st_ja, 200)
        self.assertTrue(corpo_ja["ja_ativo"])

    def test_a3_modo_gdn_invalido_falha_alto_e_id_fast_sem_campo_nao_duplica(self) -> None:
        """A3: valor inválido de `gdn_mxfp4_modo` lança ValueError; ID `-fast` sem campo não duplica catálogo."""
        with self.assertRaises(ValueError):
            modo_gdn_mxfp4_do_estado({"modelo_ativo": {"id": "Qwen3.8-Flash-Next-fast", "gdn_mxfp4_modo": "xyz"}})

        self.motor._modelo_ativo = {"id": "Qwen3.8-Flash-Next-fast", "nome": "Qwen3.8-Flash-Next-fast"}
        self.assertEqual(modo_gdn_mxfp4_do_estado(self.motor.estado()), 1)
        st_cat, cat = self._requisitar("GET", "/api/modelos")
        self.assertEqual(st_cat, 200)
        ids = [m["id"] for m in cat["modelos"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(cat["modelos"][0]["id"], "Qwen3.8-Flash-Next-fast")
        self.assertTrue(cat["modelos"][0]["ativo"])

    def test_a4_troca_bloqueia_novas_geracoes_na_fila_e_libera_em_erro(self) -> None:
        """A4: após 202 de troca, `FilaMultiplexada` recusa novas gerações até reconciliar ou falhar."""
        cab_local = {"X-Solicitacao-Local": "1"}
        fila: FilaMultiplexada = self.servidor.motor
        st_ok, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen3.8-Flash-Next"}, cab_local)
        self.assertEqual(st_ok, 202)
        with self.assertRaises(ErroTrocaModeloEmAndamento):
            fila.conferir_pedido({"id": "req_bloqueada", "mensagens": [{"papel": "user", "conteudo": "oi"}]})
        eventos = list(fila.gerar({"id": "req_bloqueada_gerar", "mensagens": [{"papel": "user", "conteudo": "oi"}]}))
        self.assertEqual(len(eventos), 1)
        self.assertEqual(eventos[0]["tipo"], "erro")
        self.assertIn("A model switch is in progress", eventos[0]["mensagem"])

        # Reconciliação libera a fila para novas gerações.
        self.motor._modelo_ativo = {"id": "Qwen3.8-Flash-Next", "nome": "Qwen3.8-Flash-Next", "gdn_mxfp4_modo": 0}
        st_tr, tr = self._requisitar("GET", "/api/modelo/troca")
        self.assertEqual(st_tr, 200)
        self.assertFalse(tr["em_andamento"])
        self.assertFalse(fila._bloqueada_para_troca)

        # Falha no executor também libera a fila atomicamente.
        def _falhar(*_args) -> None:
            raise RuntimeError("falha simulada")

        self.controlador._executor = _falhar
        st_err, _ = self._requisitar("POST", "/api/modelo/trocar", {"modelo": "Qwen4-35B-A3B"}, cab_local)
        self.assertEqual(st_err, 500)
        self.assertFalse(fila._bloqueada_para_troca)


if __name__ == "__main__":
    unittest.main()
