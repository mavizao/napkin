"""Testes do pré-aquecimento Engram do servidor (frente E16), sem GPU, sem residente e sem o checkpoint real.

Responsabilidades:
- Montar um checkpoint sintético com o mesmo contrato da tabela PLE do HOST (índice, três arquivos safetensors, os
  vetores I64 das constantes, a escala BF16, três shards FP8 [L, 160] com o último menor e `config.json`), com os dados
  FP8 esparsos (só os cabeçalhos ocupam disco).
- Conferir o hash n-gram (`ids_ngram_token`) contra uma derivação independente que imita o C++ (divisão truncada em
  int64 e correção do resto negativo), os casos do EOS e a invariância à partição do prompt.
- Conferir o mapa da tabela (localização, faixas de página com a linha que cruza a borda, recusas do contrato), a
  regra de fatias, os pedaços do plano e a thread por requisição (janela de liberação, cancelamento, erro, recibo).

@package testes
@llmdoc Testes unittest (biblioteca padrão). `montar_checkpoint_sintetico` também é usado pela conferência contra o
        `ids_ngram` e o `TabelaPLE::localizar` do C++ (ferramentas/conferir_ids_contra_cpp.py do pacote da E16).
        No porte para o servidor de vagas (E16-PORTE-B4-20261202) sai a classe do MotorReal da troca por requisição
        (a opção ficou só no lote e na sessão aberta M8B); os ganchos estão em test_preaquecimento_lote.py e
        test_preaquecimento_sessao.py.
"""

from __future__ import annotations

import ctypes
import json
import random
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from napkin.server.motor import preaquecimento_engram as pe
from napkin.server.motor.real import PEDACO_M8B, plano_prefill

EOS_SINTETICO = 248044
MULTIPLICADORES_SINTETICOS = [0x5851F42D4C957F2D, -0x61C8864680B583EB, 0x2545F4914F6CDD1D]
TAMANHOS_SINTETICOS = [4093, 4099, 4111, 4127, 4129, 4133, 4139, 4153, 4157, 4159, 4177, 4201, 4211, 4217, 4219, 4229]
LINHAS_SHARD_SINTETICO = 30000


def _safetensors(caminho: Path, tensores: list[tuple[str, str, list[int], bytes | int]]) -> None:
    """Escreve um arquivo safetensors com os tensores na ordem dada.

    @param caminho arquivo de saída.
    @param tensores (nome, dtype, forma, bytes do dado ou tamanho em bytes de um dado esparso de zeros).
    @return None
    @throws OSError falha de escrita.
    @llmdoc O cabeçalho JSON tem tamanho qualquer (não alinhado), então as linhas FP8 cruzam bordas de página. Os dados
            esparsos são criados por truncate (sem ocupar disco).
    """
    cabecalho, dados, deslocamento = {}, [], 0
    for nome, dtype, forma, dado in tensores:
        tamanho = dado if isinstance(dado, int) else len(dado)
        cabecalho[nome] = {"dtype": dtype, "shape": forma, "data_offsets": [deslocamento, deslocamento + tamanho]}
        dados.append(dado)
        deslocamento += tamanho
    texto = json.dumps(cabecalho).encode("utf-8")
    with open(caminho, "wb") as arquivo:
        arquivo.write(struct.pack("<Q", len(texto)))
        arquivo.write(texto)
        for dado in dados:
            if isinstance(dado, int):
                arquivo.truncate(arquivo.tell() + dado)
                arquivo.seek(0, 2)
            else:
                arquivo.write(dado)


def montar_checkpoint_sintetico(pasta: Path, eos: int = EOS_SINTETICO, largura: int = 160) -> dict:
    """Monta o checkpoint sintético da tabela PLE.

    @param pasta pasta vazia de destino.
    @param eos `text_config.eos_token_id` do config.json.
    @param largura largura em bytes de cada linha FP8 da tabela PLE (ex.: 128 ou 160).
    @return dict multiplicadores, tamanhos, deslocamentos, linhas, linhas_shard, largura e eos usados.
    @throws OSError falha de escrita.
    @llmdoc Arquivo 1: constantes e escala; arquivo 2: shards 0 e 1; arquivo 3: shard 2 (o resto, menor que L). Um
            multiplicador negativo exercita a conversão I64 → U64 do hash.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    deslocamentos, linhas = [], 0
    for tamanho in TAMANHOS_SINTETICOS:
        deslocamentos.append(linhas)
        linhas += tamanho
    resto = linhas - 2 * LINHAS_SHARD_SINTETICO
    p = pe.PREFIXO
    _safetensors(pasta / "model-00001-of-00003.safetensors", [
        (p + "layer_multipliers", "I64", [3], struct.pack("<3q", *MULTIPLICADORES_SINTETICOS)),
        (p + "ngram_heads_vocab_sizes", "I64", [16], struct.pack("<16q", *TAMANHOS_SINTETICOS)),
        (p + "ngram_heads_offsets", "I64", [16], struct.pack("<16q", *deslocamentos)),
        (p + "ngram_embedding.weight_scale", "BF16", [], struct.pack("<H", 0x3F80))])
    _safetensors(pasta / "model-00002-of-00003.safetensors", [
        ("outro.tensor", "BF16", [7], 14),
        (p + "ngram_embedding.shard_0.weight", "F8_E4M3", [LINHAS_SHARD_SINTETICO, largura],
         LINHAS_SHARD_SINTETICO * largura),
        (p + "ngram_embedding.shard_1.weight", "F8_E4M3", [LINHAS_SHARD_SINTETICO, largura],
         LINHAS_SHARD_SINTETICO * largura)])
    _safetensors(pasta / "model-00003-of-00003.safetensors", [
        (p + "ngram_embedding.shard_2.weight", "F8_E4M3", [resto, largura], resto * largura)])
    mapa = {p + n: "model-00001-of-00003.safetensors" for n in (
        "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets", "ngram_embedding.weight_scale")}
    mapa["outro.tensor"] = "model-00002-of-00003.safetensors"
    mapa[p + "ngram_embedding.shard_0.weight"] = "model-00002-of-00003.safetensors"
    mapa[p + "ngram_embedding.shard_1.weight"] = "model-00002-of-00003.safetensors"
    mapa[p + "ngram_embedding.shard_2.weight"] = "model-00003-of-00003.safetensors"
    (pasta / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapa}), encoding="utf-8")
    (pasta / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": eos}}), encoding="utf-8")
    return {"multiplicadores": MULTIPLICADORES_SINTETICOS, "tamanhos": TAMANHOS_SINTETICOS,
            "deslocamentos": deslocamentos, "linhas": linhas, "linhas_shard": LINHAS_SHARD_SINTETICO,
            "largura": largura, "eos": eos}


def ids_como_no_cpp(k: pe.ConstantesPLE, anterior2: int, anterior1: int, token: int, eos: int) -> list[int]:
    """Derivação independente do hash, com a aritmética do C++ (ctypes uint64/int64 e divisão truncada).

    @param k constantes.
    @param anterior2 token duas posições antes.
    @param anterior1 token anterior.
    @param token token da posição.
    @param eos EOS.
    @return list[int] os 16 ids.
    @llmdoc Laço por deslocamento como no `ids_ngram` do HOST, com `vivo` acumulado e o resto truncado corrigido.
    """
    u64 = ctypes.c_uint64
    misto = u64(u64(token).value * u64(k.multiplicadores[0]).value).value
    vivo, anteriores, ids = True, {1: anterior1, 2: anterior2}, [0] * 16
    for desl in (1, 2):
        anterior = anteriores[desl]
        vivo = vivo and anterior != eos
        misto = u64(misto ^ u64(u64(anterior if vivo else eos).value * u64(k.multiplicadores[desl]).value).value).value
        com_sinal = ctypes.c_int64(misto).value
        for h in range(8):
            c = (desl - 1) * 8 + h
            quociente = abs(com_sinal) // k.tamanhos[c] * (1 if com_sinal >= 0 else -1)
            resto = com_sinal - quociente * k.tamanhos[c]
            if resto < 0:
                resto += k.tamanhos[c]
            ids[c] = resto + k.deslocamentos[c]
    return ids


class PedidoGravador:
    """Pedido de páginas falso: grava as faixas pedidas e a thread, sem E/S.

    @llmdoc Mesma interface de PedidoPaginasPOSIX/Win32. `antes_de_pedir` é chamado a cada pedido (instrumentação).
    """

    def __init__(self, antes_de_pedir=None, falhar_prioridade: bool = False, codigo: int = 0):
        """Zera o registro.

        @param antes_de_pedir função sem argumentos chamada antes de gravar cada pedido.
        @param falhar_prioridade baixar_prioridade lança OSError.
        @param codigo código devolvido por pedir (0 aceito).
        @return None
        @llmdoc Thread-safe por trava.
        """
        self.faixas, self.chamadas, self.fechado = [], 0, False
        self._trava = threading.Lock()
        self.antes_de_pedir, self.falhar_prioridade, self.codigo = antes_de_pedir, falhar_prioridade, codigo

    def baixar_prioridade(self) -> None:
        """Lança se configurado para falhar.

        @return None
        @throws OSError com falhar_prioridade.
        @llmdoc Simula a recusa do SetThreadPriority.
        """
        if self.falhar_prioridade:
            raise OSError(5, "SetThreadPriority refused (fake)")

    def pedir(self, faixas: list) -> int:
        """Grava as faixas.

        @param faixas (arquivo, deslocamento, bytes).
        @return int o código configurado.
        @llmdoc Chamado de várias threads.
        """
        if self.antes_de_pedir is not None:
            self.antes_de_pedir()
        with self._trava:
            self.faixas.extend(faixas)
            self.chamadas += 1
        return self.codigo

    def fechar(self) -> None:
        """Marca o fechamento.

        @return None
        @llmdoc Instrumentação.
        """
        self.fechado = True


class TestesHashEMapa(unittest.TestCase):
    """Hash n-gram, mapa da tabela, fatias e pedaços do plano.

    @llmdoc Um checkpoint sintético por classe (pasta temporária apagada no fim).
    """

    @classmethod
    def setUpClass(cls):
        """Monta o checkpoint sintético.

        @return None
        @llmdoc Os shards são esparsos.
        """
        cls._pasta = tempfile.TemporaryDirectory()
        cls.pasta = Path(cls._pasta.name)
        cls.esperado = montar_checkpoint_sintetico(cls.pasta)
        cls.mapa = pe.MapaTabelaPLE(cls.pasta)

    @classmethod
    def tearDownClass(cls):
        """Apaga a pasta.

        @return None
        @llmdoc Sem resíduo.
        """
        cls._pasta.cleanup()

    def test_constantes_e_eos_lidos(self):
        """Constantes, linhas, shards e EOS lidos do checkpoint sintético."""
        k = self.mapa.constantes
        self.assertEqual(k.multiplicadores, MULTIPLICADORES_SINTETICOS)
        self.assertEqual(k.tamanhos, TAMANHOS_SINTETICOS)
        self.assertEqual(k.deslocamentos, self.esperado["deslocamentos"])
        self.assertEqual(k.linhas, self.esperado["linhas"])
        self.assertEqual(self.mapa.eos, EOS_SINTETICO)
        self.assertEqual(len(self.mapa.shards), 3)
        self.assertEqual([p.name for p in self.mapa.arquivos],
                         ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"])

    def test_hash_contra_derivacao_do_cpp(self):
        """10.000 posições aleatórias, com EOS e tokens extremos, iguais à derivação com a aritmética do C++."""
        gerador = random.Random(20261126)
        k = self.mapa.constantes
        especiais = [0, 1, EOS_SINTETICO, 248319, 2 ** 31 - 1]
        for _ in range(10000):
            trio = [gerador.choice(especiais) if gerador.random() < 0.3 else gerador.randrange(248320)
                    for _ in range(3)]
            self.assertEqual(pe.ids_ngram_token(k, trio[0], trio[1], trio[2], EOS_SINTETICO),
                             ids_como_no_cpp(k, trio[0], trio[1], trio[2], EOS_SINTETICO), trio)

    def test_eos_interrompe_o_trigrama(self):
        """Anterior1 = EOS: o termo de ordem 2 usa EOS, qualquer que seja anterior2; anterior2 = EOS idem."""
        k = self.mapa.constantes
        a = pe.ids_ngram_token(k, 777, EOS_SINTETICO, 5, EOS_SINTETICO)
        b = pe.ids_ngram_token(k, 999, EOS_SINTETICO, 5, EOS_SINTETICO)
        self.assertEqual(a, b)
        c = pe.ids_ngram_token(k, EOS_SINTETICO, 12, 5, EOS_SINTETICO)
        self.assertEqual(c[:8], pe.ids_ngram_token(k, 31, 12, 5, EOS_SINTETICO)[:8])
        self.assertNotEqual(c[8:], pe.ids_ngram_token(k, 31, 12, 5, EOS_SINTETICO)[8:])
        for i, identificador in enumerate(a):
            self.assertGreaterEqual(identificador, k.deslocamentos[i])
            self.assertLess(identificador, k.deslocamentos[i] + k.tamanhos[i])

    def test_trecho_invariante_a_particao(self):
        """O trecho usa os anteriores reais e {EOS, EOS} antes do token 0; a união das partes é a do todo."""
        gerador = random.Random(7)
        tokens = [gerador.randrange(248320) for _ in range(5000)]
        tokens[100] = tokens[2049] = EOS_SINTETICO
        k = self.mapa.constantes
        todo = pe.ids_ngram_trecho(k, tokens, 0, len(tokens), EOS_SINTETICO)
        partes = set()
        for inicio, fim in ((0, 1), (1, 2), (2, 2048), (2048, 4096), (4096, 5000)):
            partes.update(pe.ids_ngram_trecho(k, tokens, inicio, fim, EOS_SINTETICO))
        self.assertEqual(sorted(partes), todo)
        primeiro = pe.ids_ngram_token(k, EOS_SINTETICO, EOS_SINTETICO, tokens[0], EOS_SINTETICO)
        self.assertEqual(pe.ids_ngram_trecho(k, tokens, 0, 1, EOS_SINTETICO), sorted(set(primeiro)))
        fronteira = pe.ids_ngram_token(k, tokens[2046], tokens[2047], tokens[2048], EOS_SINTETICO)
        self.assertEqual(pe.ids_ngram_trecho(k, tokens, 2048, 2049, EOS_SINTETICO), sorted(set(fronteira)))
        for inicio, fim in ((0, 0), (-1, 3), (10, 5001)):
            with self.assertRaises(ValueError):
                pe.ids_ngram_trecho(k, tokens, inicio, fim, EOS_SINTETICO)
        with self.assertRaises(ValueError):
            pe.ids_ngram_token(k, 0, 0, -1, EOS_SINTETICO)

    def test_localizar_e_faixas(self):
        """Localização por shard e arquivo, recusa fora das linhas, página dupla na borda e faixas contíguas."""
        cabecalho_2 = pe.ler_cabecalho_shard(self.pasta / "model-00002-of-00003.safetensors")
        inicio_0 = cabecalho_2[pe.PREFIXO + "ngram_embedding.shard_0.weight"]["inicio"]
        inicio_1 = cabecalho_2[pe.PREFIXO + "ngram_embedding.shard_1.weight"]["inicio"]
        inicio_2 = pe.ler_cabecalho_shard(self.pasta / "model-00003-of-00003.safetensors")[
            pe.PREFIXO + "ngram_embedding.shard_2.weight"]["inicio"]
        self.assertEqual(self.mapa.localizar(0), (0, inicio_0))
        self.assertEqual(self.mapa.localizar(29999), (0, inicio_0 + 29999 * 160))
        self.assertEqual(self.mapa.localizar(30000), (0, inicio_1))
        self.assertEqual(self.mapa.localizar(60001), (1, inicio_2 + 160))
        self.assertEqual(self.mapa.localizar(self.esperado["linhas"] - 1),
                         (1, inicio_2 + (self.esperado["linhas"] - 60001) * 160))
        for invalido in (-1, self.esperado["linhas"]):
            with self.assertRaises(ValueError):
                self.mapa.localizar(invalido)
        cruza = next(i for i in range(30000) if (inicio_0 + i * 160) // 4096 != (inicio_0 + i * 160 + 159) // 4096)
        faixas, paginas = self.mapa.faixas([cruza])
        self.assertEqual(paginas, 2)
        self.assertEqual(faixas, [(0, (inicio_0 + cruza * 160) // 4096 * 4096, 8192)])
        faixas, paginas = self.mapa.faixas(list(range(0, 1000)) + [60001, 60001])
        total_paginas = sum(b for _, _, b in faixas) // 4096
        self.assertEqual(total_paginas, paginas)
        self.assertEqual([a for a, _, _ in faixas], [0, 1])
        self.assertEqual(faixas[0][1], inicio_0 // 4096 * 4096)
        self.assertEqual(faixas[0][1] + faixas[0][2], (inicio_0 + 1000 * 160 - 1) // 4096 * 4096 + 4096)

    def test_recusas_do_contrato(self):
        """Shard 0 ausente, intermediários desiguais, constantes incoerentes e EOS ausente são recusados."""
        with tempfile.TemporaryDirectory() as temporaria:
            pasta = Path(temporaria)
            montar_checkpoint_sintetico(pasta)
            (pasta / "config.json").write_text(json.dumps({"text_config": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                pe.MapaTabelaPLE(pasta)
            montar_checkpoint_sintetico(pasta)
            indice = json.loads((pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))
            del indice["weight_map"][pe.PREFIXO + "ngram_embedding.shard_0.weight"]
            (pasta / "model.safetensors.index.json").write_text(json.dumps(indice), encoding="utf-8")
            with self.assertRaises(ValueError):
                pe.MapaTabelaPLE(pasta)
        with self.assertRaises(ValueError):
            pe.ConstantesPLE([1, 2, 3], [5] * 16, [0] * 16)
        with self.assertRaises(ValueError):
            pe.ConstantesPLE([1, 2], [5] * 16, [5 * i for i in range(16)])

    def test_largura_ple_dinamica_e_recusas(self):
        """Suporta largura PLE dinâmica ([L, 128] e [L, 160]), linhas multipágina e recusa inconsistências.

        @return None
        @llmdoc Exercita a generalização para modelos como Qwen4-35B-A3B (128 B) e Qwen3.8-Flash-Next (160 B),
                incluindo cruzamento de fronteira de 4 KiB, largura > 4 KiB, desalinhamento e divergência entre shards.
        """
        self.assertEqual(self.mapa.largura, 160)

        with tempfile.TemporaryDirectory() as temporaria:
            pasta_128 = Path(temporaria) / "w128"
            montar_checkpoint_sintetico(pasta_128, largura=128)
            mapa_128 = pe.MapaTabelaPLE(pasta_128)
            self.assertEqual(mapa_128.largura, 128)
            inicio_0 = mapa_128.shards[0][1]
            self.assertEqual(mapa_128.localizar(0), (0, inicio_0))
            self.assertEqual(mapa_128.localizar(7), (0, inicio_0 + 7 * 128))
            self.assertEqual(mapa_128.localizar(LINHAS_SHARD_SINTETICO), (0, mapa_128.shards[1][1]))
            cruza = next(i for i in range(LINHAS_SHARD_SINTETICO)
                         if (inicio_0 + i * 128) // 4096 != (inicio_0 + i * 128 + 127) // 4096)
            faixas_c, paginas_c = mapa_128.faixas([cruza])
            self.assertEqual(paginas_c, 2)
            self.assertEqual(faixas_c, [(0, (inicio_0 + cruza * 128) // 4096 * 4096, 8192)])
            pre = pe.PreaquecimentoEngram(pasta_128)
            try:
                self.assertEqual(pre.mapa.largura, 128)
            finally:
                pre.fechar()

            # Largura não múltipla de 16 recusada.
            pasta_desalinhada = Path(temporaria) / "w150"
            montar_checkpoint_sintetico(pasta_desalinhada, largura=150)
            with self.assertRaisesRegex(ValueError, "multiple of 16"):
                pe.MapaTabelaPLE(pasta_desalinhada)

            # Divergência de largura entre shard 0 (128) e shard 1 (160) recusada.
            pasta_divergente = Path(temporaria) / "divergente"
            montar_checkpoint_sintetico(pasta_divergente, largura=128)
            p = pe.PREFIXO
            _safetensors(pasta_divergente / "model-00002-of-00003.safetensors", [
                ("outro.tensor", "BF16", [7], 14),
                (p + "ngram_embedding.shard_0.weight", "F8_E4M3", [LINHAS_SHARD_SINTETICO, 128],
                 LINHAS_SHARD_SINTETICO * 128),
                (p + "ngram_embedding.shard_1.weight", "F8_E4M3", [LINHAS_SHARD_SINTETICO, 160],
                 LINHAS_SHARD_SINTETICO * 160)])
            with self.assertRaisesRegex(ValueError, "differs from shard 0 width 128"):
                pe.MapaTabelaPLE(pasta_divergente)

            # Shard com zero linhas recusado.
            pasta_zero = Path(temporaria) / "zero_linhas"
            montar_checkpoint_sintetico(pasta_zero, largura=128)
            _safetensors(pasta_zero / "model-00002-of-00003.safetensors", [
                ("outro.tensor", "BF16", [7], 14),
                (p + "ngram_embedding.shard_0.weight", "F8_E4M3", [0, 128], 0),
                (p + "ngram_embedding.shard_1.weight", "F8_E4M3", [LINHAS_SHARD_SINTETICO, 128],
                 LINHAS_SHARD_SINTETICO * 128)])
            with self.assertRaisesRegex(ValueError, r"outside FP8 E4M3 \[L, W\]"):
                pe.MapaTabelaPLE(pasta_zero)

            # Linha maior que 1 página (> 4 KiB) inclui todas as páginas intermediárias.
            pasta_larga = Path(temporaria) / "w8192"
            montar_checkpoint_sintetico(pasta_larga, largura=8192)
            mapa_larga = pe.MapaTabelaPLE(pasta_larga)
            _, desl_larga = mapa_larga.localizar(0)
            esperado_pags = (desl_larga + 8192 - 1) // 4096 - (desl_larga // 4096) + 1
            faixas_l, paginas_l = mapa_larga.faixas([0])
            self.assertEqual(paginas_l, esperado_pags)
            self.assertEqual(faixas_l, [(0, (desl_larga // 4096) * 4096, esperado_pags * 4096)])

    def test_fatias_e_pedacos_do_plano(self):
        """Regra das fatias e pedaços derivados dos planos reais do plano_prefill."""
        self.assertEqual(pe.fatias_pedido(0), 0)
        self.assertEqual(pe.fatias_pedido(1), 1)
        self.assertEqual(pe.fatias_pedido(256), 1)
        self.assertEqual(pe.fatias_pedido(257), 2)
        self.assertEqual(pe.fatias_pedido(10 ** 6), 64)
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(30000, 2048, True)),
                         [(0, 8192), (8192, 16384), (16384, 24576), (24576, 30000)])
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(24586, 2048, True)),
                         [(0, 8192), (8192, 16384), (16384, 24586)])
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(19600, 2048, True)), [(0, 19600)])
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(18442, 2048, True)), [(0, 18442)])
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(8000, 2048, True)), [(0, 8000)])
        self.assertEqual(pe.pedacos_do_plano(plano_prefill(10, 2048, True)), [])
        planos_257000 = pe.pedacos_do_plano(plano_prefill(257000, 2048, True))
        self.assertEqual(len(planos_257000), 32)
        self.assertEqual(planos_257000[-1], (31 * PEDACO_M8B, 257000))

    def test_pedir_em_fatias_paralelo_e_erros(self):
        """pedir_em_fatias particiona em 2 e 64 fatias, conta recusas, propaga erro de f>=1 e junta em falha de start.

        @return None
        @llmdoc Exercita o caminho paralelo real (257 e 20.000 faixas não contíguas), propagação do erro da menor fatia
                e o try/finally de join quando Thread.start() falha no meio do laço.
        """
        self.assertEqual(pe.pedir_em_fatias(PedidoGravador(), []), (0, 0, 0))

        for total_faixas, fatias_esperadas in ((257, 2), (20000, 64)):
            faixas = [(0, i * 8192, 4096) for i in range(total_faixas)]
            trava = threading.Lock()
            recebidas: list[tuple[int, int, int]] = []
            chamadas = 0
            prioridades = 0

            class PedidoParalelo:
                """Pedido sintético thread-safe que grava chamadas e simula recusas determinísticas."""

                def baixar_prioridade(self_p) -> None:
                    nonlocal prioridades
                    with trava:
                        prioridades += 1

                def pedir(self_p, fatia: list[tuple[int, int, int]]) -> int:
                    nonlocal chamadas
                    with trava:
                        chamadas += 1
                        recebidas.extend(fatia)
                    primeiro_idx = fatia[0][1] // 8192
                    if total_faixas == 20000:
                        if primeiro_idx == 20000 * 3 // 64:
                            return 1455
                        if primeiro_idx == 20000 * 60 // 64:
                            return 87
                    return 0

            fatias, recusadas, ultimo = pe.pedir_em_fatias(PedidoParalelo(), faixas)
            self.assertEqual(fatias, fatias_esperadas)
            self.assertEqual(chamadas, fatias_esperadas)
            self.assertEqual(prioridades, fatias_esperadas - 1)
            self.assertEqual(sorted(recebidas), faixas)
            if total_faixas == 20000:
                self.assertEqual(recusadas, 2)
                self.assertEqual(ultimo, 87)
            else:
                self.assertEqual((recusadas, ultimo), (0, 0))

        # Erro em fatia trabalhadora (f >= 1) só sobe depois que as demais fatias terminam.
        faixas_3 = [(0, i * 8192, 4096) for i in range(600)]  # ceil(600/256) == 3 fatias
        concluidas = threading.Event()
        trava_err = threading.Lock()
        finalizadas = 0

        class PedidoErroFatia:
            """Lança na fatia 1 enquanto fatia 2 demora ligeiramente para provar o join antes da exceção."""

            def baixar_prioridade(self_p) -> None:
                pass

            def pedir(self_p, fatia: list[tuple[int, int, int]]) -> int:
                nonlocal finalizadas
                inicio = fatia[0][1] // 8192
                if inicio == 200:
                    raise OSError("falha na fatia 1")
                if inicio == 400:
                    time.sleep(0.05)
                with trava_err:
                    finalizadas += 1
                    if finalizadas == 2:
                        concluidas.set()
                return 0

        with self.assertRaisesRegex(OSError, "falha na fatia 1"):
            pe.pedir_em_fatias(PedidoErroFatia(), faixas_3)
        self.assertTrue(concluidas.is_set())

        # Falha em Thread.start() no meio do laço junta todas as threads já iniciadas.
        faixas_4 = [(0, i * 8192, 4096) for i in range(900)]  # ceil(900/256) == 4 fatias (3 threads auxiliares)
        iniciadas_obs: list[threading.Thread] = []
        concluiu_f1 = threading.Event()
        start_original = threading.Thread.start

        class PedidoLentoStart:
            """Demora brevemente para garantir que f=1 ainda esteja viva quando f=3 falhar no start()."""

            def baixar_prioridade(self_p) -> None:
                pass

            def pedir(self_p, fatia: list[tuple[int, int, int]]) -> int:
                time.sleep(0.05)
                concluiu_f1.set()
                return 0

        def start_falhando(self_t: threading.Thread) -> None:
            if len(iniciadas_obs) == 2:
                raise RuntimeError("can't start new thread")
            start_original(self_t)
            iniciadas_obs.append(self_t)

        with mock.patch.object(threading.Thread, "start", start_falhando):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                pe.pedir_em_fatias(PedidoLentoStart(), faixas_4)
        self.assertEqual(len(iniciadas_obs), 2)
        self.assertTrue(concluiu_f1.is_set())
        self.assertTrue(all(not t.is_alive() for t in iniciadas_obs))


class TestesThreadDaRequisicao(unittest.TestCase):
    """PreaquecimentoRequisicao e PreaquecimentoEngram com o pedido falso e com o POSIX real.

    @llmdoc O checkpoint sintético é montado uma vez por classe.
    """

    @classmethod
    def setUpClass(cls):
        """Monta o checkpoint sintético e o prompt.

        @return None
        @llmdoc 30000 tokens aleatórios, plano de pedaços do M8B.
        """
        cls._pasta = tempfile.TemporaryDirectory()
        cls.pasta = Path(cls._pasta.name)
        montar_checkpoint_sintetico(cls.pasta)
        cls.mapa = pe.MapaTabelaPLE(cls.pasta)
        gerador = random.Random(30000)
        cls.tokens = [gerador.randrange(248320) for _ in range(30000)]
        cls.plano = plano_prefill(30000, 2048, True)

    @classmethod
    def tearDownClass(cls):
        """Apaga a pasta.

        @return None
        @llmdoc Sem resíduo.
        """
        cls._pasta.cleanup()

    def test_janela_de_liberacao_e_recibo(self):
        """Só 0 e 1 antes do primeiro envio; o pedaço i só depois de liberar i − 1; recibo completo no fim."""
        feitos = []
        pedido = PedidoGravador()
        requisicao = pe.PreaquecimentoRequisicao(self.mapa, pedido, self.tokens, pe.pedacos_do_plano(self.plano))
        requisicao.iniciar()
        prazo = time.time() + 30
        while time.time() < prazo and len(requisicao._recibos) < 2:
            time.sleep(0.01)
        time.sleep(0.2)
        feitos.append(len(requisicao._recibos))
        for indice in range(4):
            requisicao.liberar_para_envio(indice)
        recibo = None
        prazo = time.time() + 30
        while time.time() < prazo and len(requisicao._recibos) < 4:
            time.sleep(0.01)
        recibo = requisicao.encerrar()
        self.assertEqual(feitos, [2])
        self.assertEqual(recibo["chunks"], 4)
        self.assertEqual(recibo["chunks_done"], 4)
        self.assertFalse(recibo["cancelled"])
        self.assertIsNone(recibo["error"])
        for i, item in enumerate(recibo["per_chunk"]):
            self.assertEqual(item["index"], i)
            self.assertLessEqual(item["released_ms"], item["start_ms"])
            esperado = pe.ids_ngram_trecho(self.mapa.constantes, self.tokens, item["start"], item["end"],
                                           self.mapa.eos)
            self.assertEqual(item["distinct_ids"], len(esperado))
            self.assertEqual(item["pages"], self.mapa.faixas(esperado)[1])
            self.assertEqual(item["refused_slices"], 0)
        self.assertEqual(recibo["per_chunk"][0]["released_ms"], 0.0)
        self.assertEqual(recibo["per_chunk"][1]["released_ms"], 0.0)
        self.assertGreater(recibo["per_chunk"][2]["released_ms"], 0.0)
        total_paginas = sum(item["pages"] for item in recibo["per_chunk"])
        self.assertEqual(sum(b for _, _, b in pedido.faixas) // 4096, total_paginas)
        self.assertEqual(requisicao.encerrar(), recibo)

    def test_cancelamento_antes_da_liberacao(self):
        """Encerrar sem liberar: só os pedaços 0 e 1 e cancelado verdadeiro, sem erro."""
        requisicao = pe.PreaquecimentoRequisicao(self.mapa, PedidoGravador(), self.tokens,
                                                 pe.pedacos_do_plano(self.plano)).iniciar()
        prazo = time.time() + 30
        while time.time() < prazo and len(requisicao._recibos) < 2:
            time.sleep(0.01)
        recibo = requisicao.encerrar()
        self.assertEqual(recibo["chunks_done"], 2)
        self.assertTrue(recibo["cancelled"])
        self.assertIsNone(recibo["error"])

    def test_erro_da_thread_vai_no_recibo(self):
        """Prioridade recusada: a thread termina, o erro vai no recibo e encerrar não lança."""
        requisicao = pe.PreaquecimentoRequisicao(self.mapa, PedidoGravador(falhar_prioridade=True), self.tokens,
                                                 pe.pedacos_do_plano(self.plano)).iniciar()
        requisicao._fio.join(10)
        recibo = requisicao.encerrar()
        self.assertEqual(recibo["chunks_done"], 0)
        self.assertFalse(recibo["cancelled"])
        self.assertIn("SetThreadPriority", recibo["error"])

    def test_recusa_consultiva_contada(self):
        """Pedido recusado pelo sistema (código ≠ 0) não é erro: vai contado no recibo."""
        requisicao = pe.PreaquecimentoRequisicao(self.mapa, PedidoGravador(codigo=1455), self.tokens[:8000],
                                                 [(0, 8000)]).iniciar()
        prazo = time.time() + 30
        while time.time() < prazo and not requisicao._recibos:
            time.sleep(0.01)
        recibo = requisicao.encerrar()
        self.assertIsNone(recibo["error"])
        self.assertEqual(recibo["per_chunk"][0]["refusal_code"], 1455)
        self.assertEqual(recibo["per_chunk"][0]["refused_slices"], recibo["per_chunk"][0]["slices"])

    def test_posix_real_e_iniciar(self):
        """PreaquecimentoEngram com o pedido POSIX real (posix_fadvise) no checkpoint sintético."""
        preaquecimento = pe.PreaquecimentoEngram(self.pasta)
        try:
            self.assertIsInstance(preaquecimento.pedido, pe.PedidoPaginasPOSIX)
            self.assertIsNone(preaquecimento.iniciar(self.tokens[:10], [1] * 10))
            with self.assertRaises(ValueError):
                preaquecimento.iniciar(self.tokens, [8192])
            requisicao = preaquecimento.iniciar(self.tokens, self.plano)
            for indice in range(4):
                requisicao.liberar_para_envio(indice)
            prazo = time.time() + 60
            while time.time() < prazo and len(requisicao._recibos) < 4:
                time.sleep(0.01)
            recibo = requisicao.encerrar()
            self.assertEqual(recibo["chunks_done"], 4, recibo)
            self.assertTrue(all(item["refusal_code"] == 0 for item in recibo["per_chunk"]))
        finally:
            preaquecimento.fechar()


if __name__ == "__main__":
    unittest.main()
