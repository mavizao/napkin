"""Testes do suporte a imagem do servidor HTTP (frente V2 da visão), sem GPU.

Responsabilidades:
- Conferir o pré-processamento (`motor/visao.py`): grade, tokens, `pixel_values` em [−1, 1], ordem do patchify
  contra uma construção independente por laços, BF16, hash diferente para imagens diferentes com a mesma grade e igual
  para a mesma imagem, recusas de imagem inválida; só o decodificador do formato declarado abre os bytes (EPS
  disfarçado de PNG nunca chega ao plugin EPS), JPEG com MPF vale como JPEG, imagem com vários quadros é recusada,
  exceção do Pillow vira ErroImagem, o limite de pixels do Pillow e o orçamento de tokens valem antes de decodificar.
- Conferir a expansão dos placeholders e a brecha dos tokens de visão escritos no texto (`montar_ids_prompt`) com um
  template falso e, quando o pacote `tokenizers` e o checkpoint existem, com o tokenizador e o template reais
  (texto puro com os mesmos IDs de antes, `<|image_pad|>` escrito vira texto comum, contagem com a imagem expandida).
- Conferir os tradutores: Anthropic com imagem na mensagem e dentro de `tool_result` (também com `is_error`), OpenAI
  com `image_url` em URL `data:`; recusa de URL http, de vídeo, de `document`, de imagem no sistema e do motor
  simulado (que não lê imagem), em `/v1/messages`, `/v1/messages/count_tokens` e `/v1/chat/completions`.
- Conferir a identidade do prefixo: chave e `fnv` do contrato da V3 (texto puro igual ao de hoje, d e imagens antes de
  G), condutor com o dublê do HOST da V3 (a mesma imagem reaproveita, outra imagem com a mesma grade não) e o
  `MotorReal` em lote (linhas `imagem` com a fonte `pixels` e a seção de memória, recusa sem `imagem_linhas_max` e
  acima de N).

@package testes
@llmdoc Testes unittest (biblioteca padrão), rodados pelo pytest do servidor. Imagens só geradas aqui (ruído com
        semente fixa). Os testes com o tokenizador real são pulados sem o pacote `tokenizers` ou sem o checkpoint; os
        que redimensionam, sem o `torch`. A prova contra o processador oficial do transformers fica em
        `/tmp/visao/prova_preprocessamento.py` (venv com transformers).
"""

from __future__ import annotations

import base64
import importlib.util
import io
import os
import struct
import sys
import time
import unittest
import warnings
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_lote as tl  # noqa: E402
from napkin.server.motor import visao  # noqa: E402
from napkin.server.motor.base import OrcamentoImagens, PedidoInvalido  # noqa: E402
from napkin.server.motor.condutor_lote import CondutorLote, SequenciaLote  # noqa: E402
from napkin.server.motor.lote_simulado import EOS_SIMULADO, ResidenteLoteSimulado  # noqa: E402
from napkin.server.motor.prefixo_kv import (fnv1a64_ids, fnv1a64_prefixo, guarda_prefixo,  # noqa: E402
                                             plano_prefill_reaproveitado)
from napkin.server.motor.protocolo_lote import (ImagemLinha, linha_imagem, linhas_imagem_max,  # noqa: E402
                                                 ler_imagem)
from napkin.server.motor.real import (MotorReal, SecaoMemoria, TravaGPU, deslocamentos_alinhados,  # noqa: E402
                                       mensagens_chatml)
from napkin.server.motor.simulado import MotorSimulado  # noqa: E402
from napkin.server.nucleo.fila import FilaMultiplexada  # noqa: E402
from napkin.server.tradutores import anthropic, openai  # noqa: E402

PRAZO_S = tl.PRAZO_S
PEDACO = 8192
PESOS_FN = "/mnt/c/mk395/pesos"
PESOS_Q4 = "/mnt/c/mk395/pesos-qwen4-35b-a3b"
IDS_VISAO = visao.IdsVisao(248053, 248054, 248056)
TEM_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None and importlib.util.find_spec("jinja2") is not None


def _torch_utilizavel() -> bool:
    """Diz se o `torch` importa e tem o `interpolate` usado na reamostragem.

    @return bool
    @llmdoc O Python do sistema pode ter um pacote `torch` incompleto; o venv do WSL e o Python do Windows têm o real.
    """
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "from_numpy") and hasattr(torch, "nn")


TEM_TORCH = _torch_utilizavel()


def png(largura: int, altura: int, semente: int) -> bytes:
    """PNG gerado com ruído determinístico.

    @param largura largura. @param altura altura. @param semente semente do ruído.
    @return bytes do PNG.
    @llmdoc Imagem gerada, sem dado de terceiros.
    """
    gerador = np.random.default_rng(semente)
    saida = io.BytesIO()
    Image.fromarray(gerador.integers(0, 256, (altura, largura, 3), dtype=np.uint8), "RGB").save(saida, "PNG")
    return saida.getvalue()


def b64(dados: bytes) -> str:
    """Base64 dos bytes.

    @param dados bytes. @return str base64 ASCII.
    @llmdoc Auxiliar.
    """
    return base64.b64encode(dados).decode("ascii")


def bloco_imagem(dados: bytes, tipo: str = "image/png") -> dict:
    """Bloco `image` Anthropic com fonte base64.

    @param dados bytes da imagem. @param tipo media_type.
    @return dict bloco.
    @llmdoc Auxiliar.
    """
    return {"type": "image", "source": {"type": "base64", "media_type": tipo, "data": b64(dados)}}


def preparada(largura: int, altura: int, valor: int = 0) -> visao.ImagemPreparada:
    """Imagem preparada sem decodificar, de cor constante.

    @param largura múltiplo de 32. @param altura múltiplo de 32. @param valor nível de cinza.
    @return visao.ImagemPreparada
    @llmdoc Para os testes de prompt, sem Pillow nem torch.
    """
    return visao.preparar_rgb(np.full((altura, largura, 3), valor, dtype=np.uint8), altura, largura)


class MotorCaptura:
    """Motor falso que guarda o pedido e responde um texto fixo.

    @llmdoc Basta para os tradutores: `conferir_pedido`, `gerar` e `contar_tokens` com o contrato de eventos.
    """

    def __init__(self) -> None:
        """Sem pedido guardado.

        @return None
        @llmdoc Construtor.
        """
        self.ultimo_pedido = None
        self.contagem = None

    def conferir_pedido(self, pedido: dict) -> None:
        """Guarda o pedido.

        @param pedido pedido do contrato. @return None
        @llmdoc Aceita sempre.
        """
        self.ultimo_pedido = pedido

    def gerar(self, pedido: dict):
        """Eventos de uma resposta curta.

        @param pedido pedido do contrato. @return iterador de eventos.
        @llmdoc Contrato mínimo do motor.
        """
        self.ultimo_pedido = pedido
        yield {"tipo": "inicio", "id": pedido.get("id", "x"), "tokens_prompt": 10, "tokens_reaproveitados": 0}
        yield {"tipo": "texto", "delta": "ok"}
        yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 1, "metricas": {}}

    def contar_tokens(self, mensagens, sistema="", ferramentas=None, escolha=None, variaveis=None) -> int:
        """Guarda as mensagens da contagem.

        @param mensagens mensagens do contrato. @param sistema sistema. @param ferramentas ferramentas.
        @param escolha escolha. @param variaveis variáveis do template.
        @return int 7.
        @llmdoc Só para conferir o que chega ao motor.
        """
        self.contagem = mensagens
        return 7

    def limites_imagem(self) -> tuple[int, int]:
        """Limites do orçamento de imagens.

        @return tuple (16384, 262144): uma imagem no teto cabe.
        @llmdoc `orcamento` troca o método por instância para outros limites.
        """
        return 16384, 262144


def orcamento(limite: int = 16384, contexto: int = 262144) -> OrcamentoImagens:
    """Orçamento de imagens sobre um motor falso com os limites dados.

    @param limite tokens de imagem por requisição. @param contexto contexto por requisição.
    @return OrcamentoImagens
    @llmdoc Para chamar os conversores dos tradutores e `imagem_de_bytes` com o orçamento.
    """
    motor = MotorCaptura()
    motor.limites_imagem = lambda: (limite, contexto)
    return OrcamentoImagens(motor)


def renderizar_falso(mensagens: list[dict], ferramentas) -> str:
    """Template falso: `<papel>` e o conteúdo, com o trio de visão para cada item `image`.

    @param mensagens mensagens do template. @param ferramentas ignoradas.
    @return str texto com `<assistant>` no fim.
    @llmdoc Mesmo comportamento dos templates reais nos itens de conteúdo (texto colado, trio por imagem).
    """
    partes = []
    for mensagem in mensagens:
        conteudo = mensagem["content"]
        if isinstance(conteudo, list):
            conteudo = "".join(item["text"] if item["type"] == "text" else visao.TRIO_IMAGEM for item in conteudo)
        partes.append("<%s>%s" % (mensagem["role"], conteudo))
    return "".join(partes) + "<assistant>"


def codificar_com_especiais(texto: str) -> list[int]:
    """Tokenizador falso que reconhece os tokens de visão escritos (como o tokenizador do checkpoint).

    @param texto texto. @return list[int] um ID por caractere e o ID do token especial onde ele aparece.
    @llmdoc Reproduz a brecha: `<|image_pad|>` escrito vira 248056.
    """
    especiais = {visao.TOKEN_INICIO_VISAO: 248053, visao.TOKEN_FIM_VISAO: 248054, visao.TOKEN_IMAGEM: 248056,
                 "<|vision_pad|>": 248055, "<|video_pad|>": 248057}
    ids, i = [], 0
    while i < len(texto):
        achado = next((t for t in especiais if texto.startswith(t, i)), None)
        if achado:
            ids.append(especiais[achado])
            i += len(achado)
        else:
            ids.append(ord(texto[i]))
            i += 1
    return ids


def codificar_texto_comum(texto: str) -> list[int]:
    """Tokenizador falso sem os tokens de visão: um ID por caractere.

    @param texto texto. @return list[int]
    @llmdoc Par de `codificar_com_especiais`.
    """
    return [ord(c) for c in texto]


class TestesPreprocessamento(unittest.TestCase):
    """Pré-processamento e hash.

    @llmdoc Imagens de 256×256 não são redimensionadas (dispensam o torch).
    """

    def test_grade_tokens_e_valores(self):
        """256×256 dá grade (1, 16, 16), 64 tokens, [256, 1536] em [−1, 1] e BF16 de 256·1536·2 bytes."""
        imagem = visao.imagem_de_bytes(png(256, 256, 1), "image/png", None)
        self.assertEqual((imagem.grade, imagem.patches, imagem.tokens, imagem.grade_llm), ((1, 16, 16), 256, 64,
                                                                                         (1, 8, 8)))
        valores = imagem.pixel_values()
        self.assertEqual((valores.shape, valores.dtype), ((256, 1536), np.float32))
        self.assertTrue(valores.min() >= -1.0 and valores.max() <= 1.0)
        self.assertEqual(len(imagem.bytes_bf16()), 256 * 1536 * 2)
        canal = valores[0].reshape(3, 2, 16, 16)
        self.assertTrue(np.array_equal(canal[:, 0], canal[:, 1]), "quadro repetido no eixo temporal")
        self.assertEqual(len(imagem.hash), 8)

    def test_ordem_do_patchify_contra_construcao_independente(self):
        """`pixel_values` igual, valor a valor, ao montado por laços na ordem do `patchify` oficial.

        Imagem 64×96 (grade 4×6, não quadrada, para pegar troca de altura e largura): linha k de `pixel_values` é o
        patch da faixa de blocos, do bloco na faixa e da linha e coluna dentro do bloco 2×2; dentro da linha, canal,
        tempo (o quadro repetido), linha e coluna do pixel no patch.
        """
        gerador = np.random.default_rng(11)
        rgb = gerador.integers(0, 256, (64, 96, 3), dtype=np.uint8)
        imagem = visao.preparar_rgb(rgb, 64, 96)
        _t, grade_h, grade_w = imagem.grade
        esperado = []
        for bloco_linha in range(grade_h // 2):
            for bloco_coluna in range(grade_w // 2):
                for dentro_linha in range(2):
                    for dentro_coluna in range(2):
                        linha_patch = bloco_linha * 2 + dentro_linha
                        coluna_patch = bloco_coluna * 2 + dentro_coluna
                        valores = []
                        for canal in range(3):
                            for _tempo in range(2):
                                for y in range(16):
                                    for x in range(16):
                                        nivel = float(rgb[linha_patch * 16 + y, coluna_patch * 16 + x, canal])
                                        valores.append((np.float32(nivel) - np.float32(127.5)) / np.float32(127.5))
                        esperado.append(valores)
        self.assertTrue(np.array_equal(imagem.pixel_values(), np.array(esperado, dtype=np.float32)))

    def test_hash_por_conteudo(self):
        """Três imagens diferentes com a mesma grade têm hashes diferentes; a mesma imagem, o mesmo hash."""
        hashes = {visao.imagem_de_bytes(png(256, 256, semente), "image/png", None).hash for semente in (1, 2, 3)}
        self.assertEqual(len(hashes), 3)
        a, b = (visao.imagem_de_bytes(png(256, 256, 7), "image/png", None) for _ in range(2))
        self.assertEqual((a.hash, a), (b.hash, b))
        self.assertIn(a.hash.hex(), repr(a))

    def test_hash_crc32_dos_pixels_enviados(self):
        """Os 32 bits baixos do hash são o CRC-32 dos pixels BF16 que vão ao residente (contrato da fonte `pixels`).

        O residente confere o CRC-32 dos bytes que leu da seção contra esses 32 bits e recusa a imagem se diferir.
        """
        imagem = visao.imagem_de_bytes(png(256, 320, 5), "image/png", None)
        self.assertEqual(imagem.hash_inteiro & 0xFFFFFFFF, zlib.crc32(imagem.bytes_bf16()))

    def test_recusas(self):
        """Tipo divergente, base64 inválido, tipo não aceito, bytes que não são imagem e modo de 16 bits."""
        dados = png(256, 256, 1)
        dezesseis = io.BytesIO()
        Image.fromarray(np.zeros((64, 64), dtype=np.uint16)).save(dezesseis, "PNG")
        casos = [(lambda: visao.imagem_de_bytes(dados, "image/jpeg", None), "does not match the image data (PNG)"),
                 (lambda: visao.imagem_de_base64("@@@", "image/png", None), "base64"),
                 (lambda: visao.imagem_de_bytes(dados, "image/bmp", None), "unsupported media type"),
                 (lambda: visao.imagem_de_bytes(b"nada", "image/png", None), "could not decode"),
                 (lambda: visao.imagem_de_bytes(dezesseis.getvalue(), "image/png", None), "unsupported image mode"),
                 (lambda: visao.imagem_de_url_dados("data:image/png," + b64(dados), None), "data URL"),
                 (lambda: visao.redimensionamento_inteligente(10, 3000), "aspect ratio")]
        for chamada, trecho in casos:
            with self.subTest(trecho=trecho), self.assertRaises(visao.ErroImagem) as erro:
                chamada()
            self.assertIn(trecho, str(erro.exception))

    def test_eps_disfarcado_de_png_nao_chega_ao_plugin_eps(self):
        """Um EPS declarado como `image/png` é recusado sem que o plugin EPS do Pillow (e o Ghostscript) o toque."""
        from PIL import EpsImagePlugin

        eps = (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 64 64\n%%EndComments\n"
               b"newpath 0 0 moveto 64 64 lineto stroke\nshowpage\n%%EOF\n")
        with Image.open(io.BytesIO(eps)) as sem_restricao:
            self.assertEqual(sem_restricao.format, "EPS", "sem a restrição o Pillow abriria o EPS")
        chamadas = []
        original = EpsImagePlugin.EpsImageFile._open

        def espiao(imagem):
            """Registra a abertura pelo plugin EPS. @param imagem arquivo. @return None @llmdoc Espião."""
            chamadas.append(imagem)
            return original(imagem)

        EpsImagePlugin.EpsImageFile._open = espiao
        try:
            for tipo in ("image/png", "image/jpeg", "image/gif", "image/webp"):
                with self.subTest(tipo=tipo), self.assertRaises(visao.ErroImagem) as erro:
                    visao.imagem_de_base64(b64(eps), tipo, None)
                self.assertIn("could not decode the image as", str(erro.exception))
        finally:
            EpsImagePlugin.EpsImageFile._open = original
        self.assertEqual(chamadas, [])

    def test_jpeg_com_varias_imagens_vale_como_jpeg(self):
        """JPEG com MPF (o Pillow o abre como `MPO`) é aceito como `image/jpeg`, com a imagem principal (quadro 0)."""
        gerador = np.random.default_rng(4)
        principal, auxiliar = (Image.fromarray(gerador.integers(0, 256, (256, 256, 3), dtype=np.uint8), "RGB")
                               for _ in range(2))
        saida = io.BytesIO()
        principal.save(saida, "MPO", save_all=True, append_images=[auxiliar])
        with Image.open(io.BytesIO(saida.getvalue())) as conferencia:
            self.assertEqual((conferencia.format, conferencia.n_frames), ("MPO", 2))
            quadro_zero = np.array(conferencia.convert("RGB"))
        imagem = visao.imagem_de_bytes(saida.getvalue(), "image/jpeg", None)
        self.assertEqual(imagem.grade, (1, 16, 16))
        self.assertTrue(np.array_equal(imagem.rgb, quadro_zero))

    def test_varios_quadros_recusados(self):
        """GIF, WebP e PNG animados (mais de um quadro) são recusados com mensagem clara, nunca cortados ao primeiro."""
        quadros = [Image.fromarray(np.full((64, 64, 3), valor, dtype=np.uint8), "RGB") for valor in (10, 200)]
        for formato, tipo in (("GIF", "image/gif"), ("WEBP", "image/webp"), ("PNG", "image/png")):
            with self.subTest(formato=formato):
                saida = io.BytesIO()
                quadros[0].save(saida, formato, save_all=True, append_images=quadros[1:], duration=100, loop=0)
                with self.assertRaises(visao.ErroImagem) as erro:
                    visao.imagem_de_bytes(saida.getvalue(), tipo, None)
                self.assertIn("multi-frame", str(erro.exception))

    def test_arquivo_corrompido_vira_erro_de_imagem(self):
        """Exceções do Pillow fora de OSError (SyntaxError do PNG quebrado, entre outras) viram ErroImagem (400)."""
        dados = bytearray(png(64, 64, 2))
        cabecalho_crc = 8 + 8 + 13
        dados[cabecalho_crc] ^= 0xFF
        truncado = png(64, 64, 3)[:60]
        idat = bytearray(png(64, 64, 5))
        posicao = idat.index(b"IDAT") + 8
        idat[posicao:posicao + 16] = b"\x00" * 16
        for nome, corpo in (("crc do IHDR", bytes(dados)), ("truncado", truncado), ("IDAT zerado", bytes(idat))):
            with self.subTest(caso=nome), self.assertRaises(visao.ErroImagem):
                visao.imagem_de_bytes(corpo, "image/png", None)

    def test_limite_de_pixels_do_pillow_antes_de_decodificar(self):
        """Área acima do `Image.MAX_IMAGE_PIXELS` é recusada pelo cabeçalho, antes do `load()`."""
        anterior = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = 256 * 256 - 1
        try:
            with warnings.catch_warnings(), self.assertRaises(visao.ErroImagem) as erro:
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                visao.imagem_de_bytes(png(256, 256, 1), "image/png", None)
        finally:
            Image.MAX_IMAGE_PIXELS = anterior
        self.assertIn("above the decoder limit", str(erro.exception))

    def test_orcamento_recusa_antes_de_decodificar(self):
        """O orçamento confere a soma antes de decodificar: a imagem que passa do limite nem é decodificada."""
        limite = orcamento(limite=100)
        visao.imagem_de_bytes(png(256, 256, 1), "image/png", limite.reservar)
        corrompida = bytearray(png(256, 256, 2))
        posicao = corrompida.index(b"IDAT") + 8
        corrompida[posicao:posicao + 16] = b"\x00" * 16
        with self.assertRaises(PedidoInvalido) as recusa:
            visao.imagem_de_bytes(bytes(corrompida), "image/png", limite.reservar)
        self.assertEqual(recusa.exception.recusa, "imagem_excedida")
        self.assertIn("128 tokens", str(recusa.exception))
        contexto = orcamento(contexto=66)
        with self.assertRaises(PedidoInvalido) as recusa:
            visao.imagem_de_bytes(png(256, 256, 1), "image/png", contexto.reservar)
        self.assertEqual(recusa.exception.recusa, "contexto_excedido")
        with self.assertRaises(PedidoInvalido) as recusa:
            visao.imagem_de_bytes(png(256, 256, 1), "image/png", OrcamentoImagens(MotorSimulado(escala_tempo=0)).reservar)
        self.assertEqual(recusa.exception.recusa, "visao_ausente")

    def test_redimensionamento(self):
        """`smart_resize`: múltiplos de 32, aumento abaixo de 65.536 px e redução acima de 16.777.216 px."""
        self.assertEqual(visao.redimensionamento_inteligente(1080, 1920), (1088, 1920))
        self.assertEqual(visao.redimensionamento_inteligente(80, 100), (256, 288))
        altura, largura = visao.redimensionamento_inteligente(4000, 4200)
        self.assertTrue(altura * largura <= visao.PIXELS_MAXIMOS and not altura % 32 and not largura % 32)

    @unittest.skipUnless(TEM_TORCH, "sem torch: a reamostragem usa o interpolate do torch")
    def test_reamostra_com_torch(self):
        """Imagem fora de múltiplo de 32 é reamostrada para a grade do `smart_resize`."""
        self.assertEqual(visao.imagem_de_bytes(png(100, 80, 3), "image/png", None).grade, (1, 16, 18))

    def test_posicoes_mrope_e_deslocamento(self):
        """Imagem 4×6 patches (2×3 blocos) no índice 4: T=4, H=4+linha, W=4+coluna; texto depois segue de 7; d=3."""
        imagem = preparada(96, 64)
        item = visao.ImagemNoPrompt(imagem, 4)
        com_rope, deslocamento = visao.posicoes_mrope([item])
        self.assertEqual((com_rope[0].rope, deslocamento), (4, -3))
        self.assertEqual(visao.deslocamento_requisicao(tuple(com_rope)), 3)
        posicoes = visao.posicoes_por_linha(12, tuple(com_rope), deslocamento)
        self.assertEqual(posicoes, [(0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (4, 4, 5), (4, 4, 6),
                                    (4, 5, 4), (4, 5, 5), (4, 5, 6), (7, 7, 7), (8, 8, 8)])


class TestesPrompt(unittest.TestCase):
    """Expansão dos placeholders e brecha dos tokens de visão, com template e tokenizador falsos.

    @llmdoc Os mesmos caminhos de `TokenizadorCheckpoint.preparar_prompt`.
    """

    def montar(self, mensagens):
        """IDs pelo template falso.

        @param mensagens mensagens do template. @return visao.PromptTokenizado
        @llmdoc Auxiliar.
        """
        return visao.montar_ids_prompt(mensagens, renderizar_falso, codificar_com_especiais, codificar_texto_comum,
                                       IDS_VISAO)

    def test_expansao_em_ordem(self):
        """Texto e duas imagens intercalados: trios expandidos na ordem, `inicio` certo e tokens de cada imagem."""
        pequena, larga = preparada(256, 256, 1), preparada(512, 256, 2)
        mensagens = mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": [
            {"tipo": "texto", "texto": "ab"}, {"tipo": "imagem", "imagem": pequena},
            {"tipo": "texto", "texto": "c"}, {"tipo": "imagem", "imagem": larga}]}]})
        prompt = self.montar(mensagens)
        esperado = ([ord(c) for c in "<user>ab"] + [248053] + [248056] * 64 + [248054] + [ord("c")] + [248053]
                    + [248056] * 128 + [248054] + [ord(c) for c in "<assistant>"])
        self.assertEqual(prompt.ids, esperado)
        self.assertEqual([(item.imagem, item.inicio) for item in prompt.imagens], [(pequena, 9), (larga, 76)])

    def test_marcador_resiste_a_reordenacao(self):
        """Um template que renderiza as mensagens de trás para frente ainda casa cada trio com a sua imagem."""
        a, b = preparada(256, 256, 1), preparada(512, 256, 2)
        mensagens = mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": [{"tipo": "imagem", "imagem": a}]},
                                                    {"papel": "assistant", "conteudo": "x"},
                                                    {"papel": "user", "conteudo": [{"tipo": "imagem", "imagem": b}]}]})
        prompt = visao.montar_ids_prompt(mensagens, lambda m, f: renderizar_falso(m[::-1], f), codificar_com_especiais,
                                         codificar_texto_comum, IDS_VISAO)
        self.assertEqual([item.imagem for item in prompt.imagens], [b, a])
        self.assertEqual(prompt.ids.count(248056), 64 + 128)

    def test_brecha_token_escrito_vira_texto(self):
        """`<|image_pad|>` e `<|vision_start|>` escritos no texto (com e sem imagem) não geram token de visão."""
        texto = "veja <|image_pad|> e <|vision_start|>x"
        so_texto = self.montar([{"role": "user", "content": texto}])
        self.assertFalse(set(so_texto.ids) & {248053, 248054, 248055, 248056, 248057})
        self.assertEqual(so_texto.ids, codificar_texto_comum(renderizar_falso([{"role": "user", "content": texto}],
                                                                              None)))
        com_imagem = self.montar(mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": [
            {"tipo": "texto", "texto": texto}, {"tipo": "imagem", "imagem": preparada(256, 256)}]}]}))
        self.assertEqual((com_imagem.ids.count(248056), com_imagem.ids.count(248053)), (64, 1))

    def test_texto_puro_segue_o_caminho_de_sempre(self):
        """Sem imagem e sem token escrito, os IDs são os do tokenizador original sobre o template inteiro."""
        mensagens = [{"role": "user", "content": "texto comum"}]
        self.assertEqual(self.montar(mensagens).ids, codificar_com_especiais(renderizar_falso(mensagens, None)))

    def test_imagem_so_em_user_e_tool(self):
        """Imagem no assistente é recusada na conversão para o template."""
        with self.assertRaises(ValueError):
            mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": "a"}, {"papel": "assistant", "conteudo": [
                {"tipo": "imagem", "imagem": preparada(256, 256)}]}]})


@unittest.skipUnless(TEM_TOKENIZERS and os.path.isfile(PESOS_FN + "/tokenizer.json")
                     and os.path.isfile(PESOS_Q4 + "/tokenizer.json"), "sem tokenizers, jinja2 ou checkpoints")
class TestesTokenizadorReal(unittest.TestCase):
    """Tokenizador e template reais do Flash-Next e do Qwen4.

    @llmdoc Só leitura dos arquivos do checkpoint.
    """

    def test_texto_puro_igual_e_brecha_fechada(self):
        """Texto puro: IDs iguais aos do caminho antigo; `<|image_pad|>` escrito: nenhum ID de visão."""
        from napkin.server import serve_395
        from napkin.server.motor.real import TokenizadorCheckpoint

        for pasta in (PESOS_FN, PESOS_Q4):
            with self.subTest(pasta=pasta):
                tokenizador = TokenizadorCheckpoint(pasta)
                original = serve_395.carregar_tokenizador(pasta)
                mensagens = [{"role": "system", "content": "Seja breve."}, {"role": "user", "content": "Olá, mundo!"}]
                antigo = serve_395.tokenizar(original, serve_395.montar_prompt(pasta, mensagens))
                self.assertEqual(tokenizador.ids_prompt(mensagens), antigo)
                brecha = tokenizador.ids_prompt([{"role": "user", "content": "a <|image_pad|> b <|vision_end|>"}])
                self.assertFalse(set(brecha) & {248053, 248054, 248055, 248056, 248057})

    def test_contagem_com_imagem_expandida(self):
        """A imagem soma exatamente tokens + 2 IDs (início, pads e fim) ao prompt."""
        from napkin.server.motor.real import TokenizadorCheckpoint

        imagem = preparada(256, 256)
        for pasta in (PESOS_FN, PESOS_Q4):
            with self.subTest(pasta=pasta):
                tokenizador = TokenizadorCheckpoint(pasta)
                sem = tokenizador.ids_prompt(mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": "Oi"}]}))
                com = tokenizador.preparar_prompt(mensagens_chatml({"mensagens": [{"papel": "user", "conteudo": [
                    {"tipo": "imagem", "imagem": imagem}, {"tipo": "texto", "texto": "Oi"}]}]}))
                self.assertEqual(len(com.ids), len(sem) + imagem.tokens + 2)
                self.assertEqual(com.ids.count(248056), imagem.tokens)


class RotasFalsas:
    """Roteador falso: guarda as rotas registradas.

    @llmdoc Mesmo contrato do roteador do núcleo.
    """

    def __init__(self) -> None:
        """Mapa vazio. @return None @llmdoc Construtor."""
        self.mapa = {}

    def registrar(self, metodo: str, caminho: str, funcao) -> None:
        """Guarda a rota. @param metodo método. @param caminho caminho. @param funcao manipulador. @return None
        @llmdoc Auxiliar."""
        self.mapa[(metodo, caminho)] = funcao


def chamar(rotas: RotasFalsas, caminho: str, corpo: dict, motor) -> dict:
    """Chama uma rota POST com o contexto mínimo.

    @param rotas roteador. @param caminho rota. @param corpo corpo JSON. @param motor motor.
    @return dict resposta do manipulador.
    @llmdoc Auxiliar.
    """
    return rotas.mapa[("POST", caminho)]({"corpo": corpo, "cabecalhos": {}, "consulta": {}, "motor": motor,
                                          "registro": None})


class TestesTradutores(unittest.TestCase):
    """Tradutores Anthropic e OpenAI com imagem.

    @llmdoc Imagens de 256×256 (sem redimensionar).
    """

    def setUp(self):
        """Rotas dos dois tradutores e uma imagem gerada.

        @return None
        @llmdoc Antes de cada teste.
        """
        self.rotas = RotasFalsas()
        anthropic.registrar_rotas(self.rotas)
        openai.registrar_rotas(self.rotas)
        self.dados = png(256, 256, 5)
        self.imagem = visao.imagem_de_bytes(self.dados, "image/png", None)

    def test_anthropic_imagem_na_mensagem_em_ordem(self):
        """Texto, imagem e texto viram três partes na ordem; textos seguidos continuam unidos por linha nova."""
        corpo = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}, bloco_imagem(self.dados),
            {"type": "text", "text": "c"}]}]}
        pedido = anthropic.converter_corpo(corpo, orcamento())
        conteudo = pedido["mensagens"][0]["conteudo"]
        self.assertEqual([parte["tipo"] for parte in conteudo], ["texto", "imagem", "texto"])
        self.assertEqual((conteudo[0]["texto"], conteudo[1]["imagem"], conteudo[2]["texto"]), ("a\nb", self.imagem, "c"))
        texto = anthropic.converter_corpo({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}, orcamento())
        self.assertEqual(texto["mensagens"][0]["conteudo"], "a\nb")

    def test_anthropic_imagem_no_tool_result(self):
        """Imagem dentro de `tool_result` vira parte da mensagem `tool`; com `is_error`, o prefixo vem antes."""
        historico = [{"role": "user", "content": "leia"},
                     {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]}]
        for erro, primeiro in ((False, None), (True, anthropic.PREFIXO_ERRO_FERRAMENTA)):
            with self.subTest(is_error=erro):
                corpo = {"model": "m", "max_tokens": 10, "messages": historico + [{"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "is_error": erro,
                     "content": [bloco_imagem(self.dados), {"type": "text", "text": "ok"}]}]}]}
                mensagem = anthropic.converter_corpo(corpo, orcamento())["mensagens"][2]
                self.assertEqual((mensagem["papel"], mensagem["id_chamada"]), ("tool", "t1"))
                tipos = [parte["tipo"] for parte in mensagem["conteudo"]]
                if primeiro is None:
                    self.assertEqual(tipos, ["imagem", "texto"])
                else:
                    self.assertEqual(tipos, ["texto", "imagem", "texto"])
                    self.assertEqual(mensagem["conteudo"][0]["texto"], primeiro)

    def test_anthropic_recusas(self):
        """URL http, `file`, vídeo, `document`, imagem no sistema e imagem no assistente saem 400 sem chamar o motor."""
        url = {"type": "image", "source": {"type": "url", "url": "http://exemplo.invalido/a.png"}}
        casos = [
            ({"messages": [{"role": "user", "content": [url]}]}, "image URLs are not supported"),
            ({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f"}}]}]},
             "only 'base64'"),
            ({"messages": [{"role": "user", "content": [{"type": "video", "source": {}}]}]}, "video is not supported"),
            ({"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]}, "'document' blocks"),
            ({"system": [bloco_imagem(self.dados)], "messages": [{"role": "user", "content": "a"}]},
             "only accepted in user messages"),
            ({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": [
                bloco_imagem(self.dados)]}]}, "only accepted in user messages"),
        ]
        for extra, trecho in casos:
            with self.subTest(trecho=trecho):
                motor = MotorCaptura()
                resposta = chamar(self.rotas, "/v1/messages", {"model": "m", "max_tokens": 10, **extra}, motor)
                self.assertEqual((resposta["status"], resposta["json"]["error"]["type"]), (400, "invalid_request_error"))
                self.assertIn(trecho, resposta["json"]["error"]["message"])
                self.assertIsNone(motor.ultimo_pedido)

    def test_anthropic_motor_sem_visao_recusa_com_400(self):
        """O motor simulado recusa a imagem com 400 em `/v1/messages` e em `count_tokens`."""
        corpo = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [bloco_imagem(self.dados)]}]}
        for caminho in ("/v1/messages", "/v1/messages/count_tokens"):
            with self.subTest(caminho=caminho):
                resposta = chamar(self.rotas, caminho, corpo, MotorSimulado(escala_tempo=0))
                self.assertEqual((resposta["status"], resposta["json"]["error"]["type"]), (400, "invalid_request_error"))
                self.assertIn("images are not supported by the simulated engine", resposta["json"]["error"]["message"])

    def test_anthropic_count_tokens_entrega_a_imagem_ao_motor(self):
        """A contagem lê só o cabeçalho da imagem e a entrega ao motor, que conta a expansão: mesma grade, sem pixels."""
        motor = MotorCaptura()
        resposta = chamar(self.rotas, "/v1/messages/count_tokens", {"model": "m", "messages": [
            {"role": "user", "content": [bloco_imagem(self.dados), {"type": "text", "text": "x"}]}]}, motor)
        self.assertEqual(resposta["json"], {"input_tokens": 7})
        contada = motor.contagem[0]["conteudo"][0]["imagem"]
        self.assertEqual((contada.grade, contada.tokens), (self.imagem.grade, self.imagem.tokens))
        self.assertIsNone(contada.rgb)
        with self.assertRaises(ValueError):
            contada.bytes_bf16()

    def test_count_tokens_nao_decodifica_os_pixels(self):
        """`so_cabecalho` não chama o `load()` do Pillow e conta os mesmos tokens que a imagem decodificada."""
        from unittest import mock

        grande = png(1024, 704, 3)  # múltiplos de 32: sem reamostragem (o torch pode faltar no ambiente)
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("load() na contagem")):
            so_cabecalho = visao.imagem_de_bytes(grande, "image/png", None, so_cabecalho=True)
        decodificada = visao.imagem_de_bytes(grande, "image/png", None)
        self.assertEqual((so_cabecalho.grade, so_cabecalho.tokens), (decodificada.grade, decodificada.tokens))

    def test_area_acima_do_teto_recusada_pelo_cabecalho(self):
        """PNG de cor sólida acima de PIXELS_MAXIMOS_ENTRADA: 400 pelo cabeçalho, sem decodificar, nas duas rotas."""
        from unittest import mock

        lado = 5800  # 5800² = 33.640.000 > 33.554.432
        imagem = Image.new("L", (lado, lado), 7)
        saida = io.BytesIO()
        imagem.save(saida, format="PNG", optimize=True)
        dados = saida.getvalue()
        self.assertLess(len(dados), 200_000)
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("load() acima do teto")):
            with self.assertRaises(visao.ErroImagem) as erro:
                visao.imagem_de_bytes(dados, "image/png", None)
            self.assertIn("above the limit of %d pixels" % visao.PIXELS_MAXIMOS_ENTRADA, str(erro.exception))
            for caminho in ("/v1/messages", "/v1/messages/count_tokens"):
                with self.subTest(caminho=caminho):
                    motor = MotorCaptura()
                    resposta = chamar(self.rotas, caminho, {"model": "m", "max_tokens": 10, "messages": [
                        {"role": "user", "content": [bloco_imagem(dados)]}]}, motor)
                    self.assertEqual(resposta["status"], 400, resposta)
                    self.assertIn("above the limit", resposta["json"]["error"]["message"])

    def test_motor_sem_visao_pela_fila_real(self):
        """Pela `FilaMultiplexada`, o simulado recusa a imagem com 400 nas três rotas (nunca 500 por falta de método)."""
        fila = FilaMultiplexada(MotorSimulado(escala_tempo=0), tl.RegistroMemoria())
        corpo = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [bloco_imagem(self.dados)]}]}
        corpo_openai = {"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(self.dados)}}]}]}
        for caminho, dados in (("/v1/messages", corpo), ("/v1/messages/count_tokens", corpo),
                               ("/v1/chat/completions", corpo_openai)):
            with self.subTest(caminho=caminho):
                resposta = chamar(self.rotas, caminho, dados, fila)
                self.assertEqual(resposta["status"], 400, resposta)
                self.assertIn("images are not supported by the simulated engine",
                              resposta["json"]["error"]["message"])

    def test_orcamento_nas_rotas(self):
        """Duas imagens de 64 tokens num motor de 100: 400 nas três rotas, sem chegar ao motor."""
        corpo = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [
            bloco_imagem(self.dados), bloco_imagem(self.dados)]}]}
        url = "data:image/png;base64," + b64(self.dados)
        corpo_openai = {"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}, {"type": "image_url", "image_url": {"url": url}}]}]}
        for caminho, dados in (("/v1/messages", corpo), ("/v1/messages/count_tokens", corpo),
                               ("/v1/chat/completions", corpo_openai)):
            with self.subTest(caminho=caminho):
                motor = MotorCaptura()
                motor.limites_imagem = lambda: (100, 262144)
                resposta = chamar(self.rotas, caminho, dados, motor)
                self.assertEqual(resposta["status"], 400)
                self.assertIn("above the engine limit of 100 image tokens", resposta["json"]["error"]["message"])
                self.assertIsNone(motor.ultimo_pedido)
                self.assertIsNone(motor.contagem)

    def test_openai_image_url_em_data_url(self):
        """`image_url` com URL `data:` vira parte de imagem; mensagens `user` seguidas se juntam com a imagem."""
        url = "data:image/png;base64," + b64(self.dados)
        sistema, mensagens = openai._traduzir_mensagens([
            {"role": "user", "content": [{"type": "text", "text": "a"},
                                         {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]},
            {"role": "user", "content": "b"}], orcamento())
        conteudo = mensagens[0]["conteudo"]
        self.assertEqual([parte["tipo"] for parte in conteudo], ["texto", "imagem", "texto"])
        self.assertEqual((conteudo[1]["imagem"], conteudo[2]["texto"]), (self.imagem, "\n\nb"))
        _, so_texto = openai._traduzir_mensagens([{"role": "user", "content": [{"type": "text", "text": "a"}]},
                                                  {"role": "user", "content": "b"}], orcamento())
        self.assertEqual(so_texto[0]["conteudo"], "a\n\nb")

    def test_openai_recusas(self):
        """URL http, vídeo, `input_image`, imagem no sistema e o motor simulado saem 400."""
        casos = [
            ({"type": "image_url", "image_url": {"url": "https://exemplo.invalido/a.png"}}, "user",
             "image URLs are not supported", "unsupported_content"),
            ({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}, "user",
             "video is not supported", "unsupported_content"),
            ({"type": "input_image", "image_url": "data:image/png;base64,AA=="}, "user", "`input_image` parts",
             "unsupported_content"),
            ({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(self.dados)}}, "system",
             "only accepted in user and tool", "unsupported_content"),
        ]
        for parte, papel, trecho, codigo in casos:
            with self.subTest(trecho=trecho):
                mensagens = [{"role": papel, "content": [parte]}] + ([{"role": "user", "content": "a"}]
                                                                     if papel == "system" else [])
                resposta = chamar(self.rotas, "/v1/chat/completions", {"model": "m", "messages": mensagens},
                                  MotorCaptura())
                self.assertEqual((resposta["status"], resposta["json"]["error"]["code"]), (400, codigo))
                self.assertIn(trecho, resposta["json"]["error"]["message"])
        resposta = chamar(self.rotas, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(self.dados)}}]}]},
            MotorSimulado(escala_tempo=0))
        self.assertEqual((resposta["status"], resposta["json"]["error"]["code"]), (400, "unsupported_content"))


def chave_com_imagem(ids: list[int], inicio: int, imagem: visao.ImagemPreparada) -> list:
    """Chave de identidade de um prompt de IDs com uma imagem em `inicio`.

    @param ids IDs (com os pads da imagem já no lugar). @param inicio primeiro pad. @param imagem imagem.
    @return list chave.
    @llmdoc Auxiliar.
    """
    return visao.chave_identidade(ids, (visao.ImagemNoPrompt(imagem, inicio),))


def ids_com_pads(total: int, inicio: int, tokens: int, semente: int = 1) -> list[int]:
    """IDs determinísticos com uma faixa de `<|image_pad|>` entre o início e o fim de visão.

    @param total tamanho. @param inicio primeiro pad. @param tokens pads. @param semente distingue o texto.
    @return list[int]
    @llmdoc Auxiliar dos testes de prefixo.
    """
    ids = [100_000 + (semente * 7919 + i * 31) % 50_000 for i in range(total)]
    ids[inicio - 1] = 248053
    ids[inicio:inicio + tokens] = [248056] * tokens
    ids[inicio + tokens] = 248054
    return ids


class TestesIdentidadePrefixo(unittest.TestCase):
    """Chave, `fnv` e reaproveitamento com imagens.

    @llmdoc Contrato da V3: `fnv1a64_prefixo` = FNV dos IDs, `FF FF FF FF`, d em int64 e as imagens antes de G.
    """

    def test_fnv_do_contrato(self):
        """Texto puro: o `fnv1a64_ids` de hoje; com imagem: a continuação com d e (inicio, t, h, w, hash)."""
        ids = ids_com_pads(5000, 100, 64)
        self.assertEqual(fnv1a64_prefixo(ids[:4096]), fnv1a64_ids(ids[:4096]))
        imagem = preparada(256, 256, 9)
        chave = chave_com_imagem(ids, 100, imagem)
        cauda = (b"\xff\xff\xff\xff" + struct.pack("<q", 64 - 8) + struct.pack("<IIIIQ", 100, 1, 8, 8,
                                                                                  imagem.hash_inteiro))
        h = fnv1a64_ids(ids[:4096])
        for byte in cauda:
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.assertEqual(fnv1a64_prefixo(chave[:4096]), h)
        outra = chave_com_imagem(ids, 100, preparada(256, 256, 10))
        self.assertNotEqual(fnv1a64_prefixo(outra[:4096]), h)
        self.assertNotEqual(outra[:4096], chave[:4096])
        self.assertEqual(visao.ids_da_chave(chave), ids)

    def test_linha_imagem(self):
        """Texto da linha `imagem`, leitura da resposta e opção do argv."""
        imagem = ImagemLinha(100, 1, 8, 8, 0xABC, "pixels Local\\s 0 393216")
        self.assertEqual(linha_imagem(2, imagem), "imagem 2 100 1 8 8 abc pixels Local\\s 0 393216")
        ler_imagem("imagem 2 64", 2, 64)
        with self.assertRaises(Exception):
            ler_imagem("imagem 2 63", 2, 64)
        self.assertEqual((linhas_imagem_max(["a", "imagem_linhas_max=16384"]), linhas_imagem_max(["a"])), (16384, None))
        with self.assertRaises(ValueError):
            linha_imagem(0, ImagemLinha(0, 2, 8, 8, 1, "ids"))


class TestesCondutorImagem(unittest.TestCase):
    """Condutor com o prefixo por vaga e linhas `imagem` sobre o dublê do HOST da V3.

    @llmdoc Uma vaga, pedaço 8192, respostas de 5 tokens.
    """

    def setUp(self):
        """Dublê com `imagem_linhas_max` e condutor com o prefixo por vaga.

        @return None
        @llmdoc Canal direto.
        """
        self.motor = ResidenteLoteSimulado(1, (5, 5), prefixo_vaga=True, imagem_linhas_max=4096)
        self.condutor = CondutorLote(self.motor.comando, 1, {EOS_SIMULADO}, prefixo_por_vaga=True,
                                     capacidade_linha=PEDACO)

    def tearDown(self):
        """Para o condutor. @return None @llmdoc Sem vaga ocupada no fim."""
        self.condutor.parar(PRAZO_S)

    def correr(self, nome: str, ids: list[int], inicio: int, imagem: visao.ImagemPreparada, bytes_fonte: int = 0):
        """Admite uma sequência com uma imagem e espera o fim.

        @param nome ID. @param ids prompt. @param inicio primeiro pad. @param imagem imagem.
        @param bytes_fonte bytes declarados na fonte `pixels`; 0 = os certos (outro valor faz o dublê recusar).
        @return tuple (sequência, último item da caixa).
        @llmdoc A fonte é `pixels` (o dublê não lê a seção).
        """
        plano = [n for _p, n in plano_prefill_reaproveitado(len(ids), 0, PEDACO)]
        linha = ImagemLinha(inicio, *imagem.grade_llm, imagem.hash_inteiro,
                            "pixels Local\\teste 0 %d" % (bytes_fonte or imagem.patches * 1536 * 2))
        sequencia = self.condutor.admitir(nome, ids, plano, 50, chave=chave_com_imagem(ids, inicio, imagem),
                                          imagens=(linha,))
        itens = []
        while not itens or itens[-1][0] not in ("concluida", "recusa", "falha_sequencia", "erro"):
            itens.append(sequencia.caixa.get(timeout=PRAZO_S))
        return sequencia, itens[-1]

    def test_mesma_imagem_reaproveita_outra_nao(self):
        """Mesma grade e outra imagem: base 0; a mesma imagem: base 4096 com o fnv do contrato aceito pelo HOST."""
        x, y = preparada(256, 256, 1), preparada(256, 256, 2)
        a = ids_com_pads(5000, 100, 64)
        seq, fim = self.correr("a", a, 100, x)
        self.assertEqual((seq.base, fim[0]), (0, "concluida"))
        self.assertEqual(self.motor.prefixos[0], chave_com_imagem(a, 100, x)[:4096])
        b = a + ids_com_pads(3000, 10, 1, semente=2)
        inicio = len(self.motor.linhas)
        seq, fim = self.correr("b", b, 100, y)
        self.assertEqual((seq.base, fim[0]), (0, "concluida"), "outra imagem com a mesma grade não reaproveita")
        self.assertEqual(self.motor.linhas[inicio], "entrar 0 8000 50")
        self.assertTrue(self.motor.linhas[inicio + 1].startswith("imagem 0 100 1 8 8 %x pixels " % y.hash_inteiro))
        seq, fim = self.correr("c", b, 100, y)
        self.assertEqual((seq.base, fim[0]), (6144, "concluida"), "a mesma imagem reaproveita o prefixo guardado")
        ultima_entrada = [linha for linha in self.motor.linhas if linha.startswith("entrar")][-1]
        self.assertEqual(ultima_entrada, "entrar 0 8000 50 reaproveitar=6144 fnv=%016x"
                         % fnv1a64_prefixo(chave_com_imagem(b, 100, y)[:6144]))

    def test_host_sem_opcao_recusa_e_libera_a_vaga(self):
        """Sem `imagem_linhas_max`, a linha `imagem` é recusada limpa e a vaga fica livre; a causa é do servidor (ele
        mandou imagem a uma troca sem visão), então a requisição recebe `falha_sequencia` (5xx), não a recusa 400."""
        self.condutor.parar(PRAZO_S)
        self.motor = ResidenteLoteSimulado(1, (5, 5), prefixo_vaga=True)
        self.condutor = CondutorLote(self.motor.comando, 1, {EOS_SIMULADO}, prefixo_por_vaga=True,
                                     capacidade_linha=PEDACO)
        _seq, fim = self.correr("a", ids_com_pads(5000, 100, 64), 100, preparada(256, 256, 1))
        self.assertEqual(fim[0], "falha_sequencia")
        self.assertIn("troca sem imagem_linhas_max", str(fim[1]))
        self.assertIsNone(self.motor._vagas[0])

    def test_recusa_pelo_tamanho_do_pedido_e_400(self):
        """Tokens de imagem acima do teto da troca: `recusa` (400 ao cliente), pela causa do motivo do HOST."""
        self.condutor.parar(PRAZO_S)
        self.motor = ResidenteLoteSimulado(1, (5, 5), prefixo_vaga=True, imagem_linhas_max=32)
        self.condutor = CondutorLote(self.motor.comando, 1, {EOS_SIMULADO}, prefixo_por_vaga=True,
                                     capacidade_linha=PEDACO)
        _seq, fim = self.correr("a", ids_com_pads(5000, 100, 64), 100, preparada(256, 256, 1))
        self.assertEqual(fim[0], "recusa")
        self.assertIn("acima de imagem_linhas_max", str(fim[1]))
        self.assertIsNone(self.motor._vagas[0])

    def test_recusa_seq_da_imagem_com_base_nao_readmite_nem_esquece_o_no(self):
        """`recusado_seq` à linha `imagem` de uma requisição com base: falha só dela, um só `entrar`, nó Radix mantido.

        A imagem cruza a guarda 4096, então vai com os pixels também com a base (a fonte `prefixo` é só para a imagem
        inteira antes dela), e os bytes errados fazem o dublê recusar. Bytes errados são defeito do servidor:
        `falha_sequencia` (5xx só desta requisição), não a recusa 400.
        """
        x = preparada(256, 256, 1)
        a = ids_com_pads(5000, 4090, 64)
        self.correr("a", a, 4090, x)
        nos = self.condutor._radix.quantidade_nos
        entradas = sum(1 for linha in self.motor.linhas if linha.startswith("entrar"))
        seq, fim = self.correr("b", a, 4090, x, bytes_fonte=1)
        self.assertEqual((seq.base, fim[0]), (4096, "falha_sequencia"))
        self.assertIn("fonte da imagem fora do contrato", str(fim[1]))
        self.assertEqual(sum(1 for linha in self.motor.linhas if linha.startswith("entrar")), entradas + 1)
        self.assertEqual(self.condutor._radix.quantidade_nos, nos)
        self.assertIsNone(self.condutor.falha)
        self.assertIsNone(self.motor._vagas[0])
        seq, fim = self.correr("c", a + list(range(100_000, 100_500)), 4090, x)
        self.assertEqual(fim[0], "concluida", "a troca segue atendendo")

    def test_duble_recusa_fontes_misturadas_como_o_host(self):
        """O dublê recusa `ids` depois de `prefixo`, `ids` com `pixels` (nas duas ordens) e `prefixo` depois de imagem
        com vetores, como o HOST, e confere a mistura antes da ordem: a linha sobreposta e misturada sai pela mistura.
        """
        pixels = "pixels Local\\teste 0 %d" % (4 * 1536 * 2)
        casos = [
            ("imagem 0 10 1 1 1 ab prefixo", "imagem 0 20 1 1 1 cd ids 5", 4096),
            ("imagem 0 10 1 1 1 ab ids 5", "imagem 0 20 1 1 1 cd " + pixels, 0),
            ("imagem 0 10 1 1 1 ab " + pixels, "imagem 0 20 1 1 1 cd ids 5", 0),
            ("imagem 0 10 1 1 1 ab " + pixels, "imagem 0 20 1 1 1 cd prefixo", 4096),
            ("imagem 0 10 1 1 1 ab " + pixels, "imagem 0 10 1 1 1 cd ids 5", 0),
        ]
        for primeira, segunda, base in casos:
            with self.subTest(primeira=primeira, segunda=segunda):
                self.assertEqual(self.motor.comando("entrar 0 5000 50"), "entrou 0")
                # A base do `prefixo` só importa para aceitar a primeira linha; o dublê a lê do estado da vaga.
                self.motor._vagas[0]["base"] = base
                self.assertEqual(self.motor.comando(primeira), "imagem 0 1")
                resposta = self.motor.comando(segunda)
                self.assertTrue(resposta.startswith("recusado_seq 0 fontes da imagem misturadas"), resposta)
                self.assertIsNone(self.motor._vagas[0])

    def test_duble_precedencia_das_recusas_como_o_host(self):
        """Linha com duas violações: o dublê recusa pela primeira na ordem do HOST (lote_justaposto.h).

        (a) mistura antes do t; (b) contagem de IDs antes do teto de linhas; (c) forma da fonte `pixels` antes da
        mistura; (d) base da fonte `prefixo` antes da ordem.
        """
        pixels = "pixels Local\\teste 0 %d" % (4 * 1536 * 2)
        casos = [
            ("a", ["imagem 0 10 1 1 1 ab " + pixels], "imagem 0 20 2 1 1 cd ids 5", 0,
             "fontes da imagem misturadas"),
            ("b", [], "imagem 0 10 1 64 65 ab ids 5", 0, "fonte da imagem fora do contrato"),
            ("c", ["imagem 0 10 1 1 1 ab ids 5"], "imagem 0 20 1 1 1 cd pixels Local\\teste 0", 0,
             "imagem pixels exige <secao> <deslocamento> <bytes>"),
            ("d", ["imagem 0 100 1 1 1 ab prefixo"], "imagem 0 50 1 1 4096 cd prefixo", 4096,
             "imagem prefixo fora da base reaproveitada"),
        ]
        for nome, antes, linha, base, esperado in casos:
            with self.subTest(caso=nome):
                self.assertEqual(self.motor.comando("entrar 0 5000 50"), "entrou 0")
                self.motor._vagas[0]["base"] = base
                for anterior in antes:
                    self.assertTrue(self.motor.comando(anterior).startswith("imagem 0 "), anterior)
                resposta = self.motor.comando(linha)
                self.assertTrue(resposta.startswith("recusado_seq 0 " + esperado), resposta)
                self.assertIsNone(self.motor._vagas[0])

    def test_imagem_inteira_no_prefixo_vai_sem_pixels(self):
        """Turno 2 com a mesma imagem inteira antes da base: linha `imagem ... prefixo`, sem a fonte `pixels`."""
        x = preparada(256, 256, 1)
        a = ids_com_pads(5000, 100, 64)
        seq, fim = self.correr("a", a, 100, x)
        self.assertEqual((seq.base, fim[0]), (0, "concluida"))
        inicio = len(self.motor.linhas)
        seq, fim = self.correr("b", a + list(range(100_000, 100_500)), 100, x)
        self.assertEqual((seq.base, fim[0]), (4096, "concluida"))
        self.assertEqual(self.motor.linhas[inicio + 1], "imagem 0 100 1 8 8 %x prefixo" % x.hash_inteiro)

    def test_recusado_na_linha_imagem_e_fatal(self):
        """`recusado <motivo>` à linha `imagem` (vaga já aberta pelo `entrou`): falha do condutor, nunca vaga livre."""
        self.condutor.parar(PRAZO_S)
        original = self.motor.comando

        def comando(linha: str) -> str:
            """Responde `recusado` a toda linha `imagem`. @param linha linha. @return str resposta.
            @llmdoc HOST que não conhece o comando."""
            return "recusado comando desconhecido" if linha.startswith("imagem ") else original(linha)

        self.condutor = CondutorLote(comando, 1, {EOS_SIMULADO}, prefixo_por_vaga=True, capacidade_linha=PEDACO)
        _seq, fim = self.correr("a", ids_com_pads(5000, 100, 64), 100, preparada(256, 256, 1))
        self.assertEqual(fim[0], "erro")
        self.assertIn("estado desconhecido", str(self.condutor.falha))
        self.assertIsNotNone(self.motor._vagas[0], "a vaga segue aberta no HOST")
        self.motor._vagas[0] = None

    def publicador(self, inicio: int, imagem: visao.ImagemPreparada) -> tuple:
        """Função `publicar` de uma imagem, como a do motor real, com seções falsas.

        @param inicio primeiro pad. @param imagem imagem.
        @return tuple (publicar, bases pedidas, seções criadas).
        @llmdoc A imagem inteira antes da base vai com a fonte `prefixo` e sem seção, como em `_publicar_imagens`.
        """
        bases, secoes = [], []

        def publicar(base: int) -> tuple:
            """@param base base efetiva. @return tuple (seção ou None, linhas). @llmdoc Registra a base e a seção."""
            bases.append(base)
            if base and inicio + imagem.tokens <= base:
                return None, (ImagemLinha(inicio, *imagem.grade_llm, imagem.hash_inteiro, "prefixo"),)
            secao = SecaoFalsa("Local\\teste-%d" % len(secoes))
            secoes.append(secao)
            fonte = "pixels %s 0 %d" % (secao.nome, imagem.patches * 1536 * 2)
            return secao, (ImagemLinha(inicio, *imagem.grade_llm, imagem.hash_inteiro, fonte),)

        return publicar, bases, secoes

    def correr_publicando(self, nome: str, ids: list[int], inicio: int, imagem: visao.ImagemPreparada) -> tuple:
        """Admite com `publicar` e conduz a caixa como `conduzir_sequencia`, publicando quando o condutor pede.

        @param nome ID. @param ids prompt. @param inicio primeiro pad. @param imagem imagem.
        @return tuple (sequência, último item, bases pedidas, seções criadas).
        @llmdoc Antes de qualquer item da caixa, o condutor não manda o `entrar` (imagens não prontas).
        """
        publicar, bases, secoes = self.publicador(inicio, imagem)
        plano = [n for _p, n in plano_prefill_reaproveitado(len(ids), 0, PEDACO)]
        sequencia = self.condutor.admitir(nome, ids, plano, 50, chave=chave_com_imagem(ids, inicio, imagem),
                                          publicar=publicar)
        while True:
            item = sequencia.caixa.get(timeout=PRAZO_S)
            if item[0] == "publicar":
                secao, linhas = sequencia.publicar(item[1])
                self.condutor.entregar_imagens(sequencia, item[1], secao, linhas)
            elif item[0] in ("concluida", "recusa", "falha_sequencia", "erro"):
                return sequencia, item, bases, secoes

    def test_publicacao_depois_da_admissao_so_fora_da_base(self):
        """Pixels publicados depois da admissão, para a base dela: turno 1 com seção (fechada pelo condutor depois da
        linha `imagem`); turno 2 com a imagem inteira antes da base, sem seção e com a fonte `prefixo`."""
        x = preparada(256, 256, 1)
        a = ids_com_pads(5000, 100, 64)
        seq, fim, bases, secoes = self.correr_publicando("a", a, 100, x)
        self.assertEqual((seq.base, fim[0], bases), (0, "concluida", [0]))
        self.assertEqual([s.fechada for s in secoes], [1])
        self.assertIsNone(seq.secao)
        inicio = len(self.motor.linhas)
        seq, fim, bases, secoes = self.correr_publicando("b", a + list(range(100_000, 100_500)), 100, x)
        self.assertEqual((seq.base, fim[0], bases, secoes), (4096, "concluida", [4096], []))
        self.assertEqual(self.motor.linhas[inicio + 1], "imagem 0 100 1 8 8 %x prefixo" % x.hash_inteiro)

    def test_entrar_espera_a_publicacao_e_cliente_fora_fecha_a_secao(self):
        """Sem a entrega das imagens o `entrar` não sai; com o cliente fora antes dela, a vaga é descartada e a seção
        entregue depois fecha na hora, sem linha nenhuma ao HOST."""
        x = preparada(256, 256, 1)
        ids = ids_com_pads(5000, 100, 64)
        publicar, _bases, secoes = self.publicador(100, x)
        plano = [n for _p, n in plano_prefill_reaproveitado(len(ids), 0, PEDACO)]
        antes = len(self.motor.linhas)
        sequencia = self.condutor.admitir("a", ids, plano, 50, chave=chave_com_imagem(ids, 100, x),
                                          publicar=publicar)
        self.assertEqual(sequencia.caixa.get(timeout=PRAZO_S), ("publicar", 0))
        self.assertEqual(len(self.motor.linhas), antes, "nenhum entrar antes da entrega")
        self.condutor.encerrar(sequencia)
        prazo = time.monotonic() + PRAZO_S
        while not sequencia.concluida and time.monotonic() < prazo:
            time.sleep(0.01)
        self.assertTrue(sequencia.concluida)
        secao, linhas = publicar(0)
        self.condutor.entregar_imagens(sequencia, 0, secao, linhas)
        self.assertEqual([s.fechada for s in secoes], [1])
        self.assertEqual(len(self.motor.linhas), antes)

    def test_readmissao_sem_prefixo_publica_de_novo(self):
        """Readmissão com base 0 de uma sequência publicada para a base antiga (imagem com a fonte `prefixo`): a seção
        antiga é solta e a caixa pede a publicação para a base 0, com o `entrar` esperando a entrega."""
        x = preparada(256, 256, 1)
        ids = ids_com_pads(5000, 100, 64)
        s = SequenciaLote("r", 0, ids, [4096, 904], 50, 1, 0.0, base=4096, fnv_base=1, via_radix=True,
                          chave=chave_com_imagem(ids, 100, x))
        antiga = SecaoFalsa("Local\\antiga")
        s.publicar, s.secao = (lambda base: (None, ())), antiga
        s.imagens = (ImagemLinha(100, *x.grade_llm, x.hash_inteiro, "prefixo"),)
        with self.condutor._condicao:
            self.condutor._readmitir_sem_prefixo(s)
        self.assertEqual((s.base, s.imagens_prontas, s.imagens, s.secao, antiga.fechada), (0, False, (), None, 1))
        self.assertEqual(s.caixa.get_nowait(), ("publicar", 0))

    def test_fnv_da_guarda_com_imagem_continua_o_hash_dos_ids(self):
        """O fnv da guarda com imagem é o do contrato, e o turno seguinte continua o hash dos IDs do anterior."""
        x = preparada(256, 256, 1)
        a = ids_com_pads(5000, 100, 64)
        seq, fim = self.correr("a", a, 100, x)
        self.assertEqual(seq.fnv_guarda, fnv1a64_prefixo(chave_com_imagem(a, 100, x)[:4096]))
        b = a + list(range(100_000, 103_000))
        with self.condutor._condicao:
            self.assertEqual(self.condutor._hash_ids_conhecido(b, guarda_prefixo(len(b))),
                             (4096, fnv1a64_ids(a[:4096])))
        seq, fim = self.correr("b", b, 100, x)
        self.assertEqual(fim[0], "concluida")
        self.assertEqual(seq.fnv_guarda, fnv1a64_prefixo(chave_com_imagem(b, 100, x)[:guarda_prefixo(len(b))]))


class SecaoFalsa:
    """Seção de memória falsa que conta os `fechar`.

    @llmdoc O condutor tem de fechar cada seção exatamente uma vez.
    """

    def __init__(self, nome: str) -> None:
        """@param nome nome da seção. @return None @llmdoc Começa aberta."""
        self.nome, self.fechada = nome, 0

    def fechar(self) -> None:
        """Conta o fechamento. @return None @llmdoc Sem efeito além da contagem."""
        self.fechada += 1


class TestesCaminhoDeTexto(unittest.TestCase):
    """O servidor só de texto sobe sem as dependências de imagem e sem os tokens de visão.

    @llmdoc Achados A5, A12, A13 e A6 do review da promoção.
    """

    def test_caminho_de_texto_sem_numpy(self):
        """Com o numpy ausente, os módulos do caminho de texto importam (o numpy da visão é tardio)."""
        import subprocess

        codigo = ("import sys; sys.modules['numpy'] = None; "
                  "import napkin.server.motor.prefixo_kv, napkin.server.motor.condutor_lote, "
                  "napkin.server.motor.real, napkin.server.motor.simulado, napkin.server.motor.lote_simulado, "
                  "napkin.server.tradutores.anthropic, napkin.server.tradutores.openai; print('ok')")
        saida = subprocess.run([sys.executable, "-B", "-c", codigo], capture_output=True, text=True,
                               cwd=str(Path(__file__).resolve().parents[1]), timeout=120)
        self.assertEqual((saida.returncode, saida.stdout.strip()), (0, "ok"), saida.stderr)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "pacote tokenizers ausente")
    def test_tokenizador_sem_tokens_de_visao(self):
        """`tokenizer.json` sem os tokens de visão: o tokenizador de texto comum carrega igual ao original, e o prompt
        de texto (mesmo com um token de visão escrito) não pede os IDs de visão."""
        import json
        import tempfile

        from tokenizers import Tokenizer, models, pre_tokenizers

        vocabulario = {"[UNK]": 0, "a": 1, "<|im_start|>": 2}
        tokenizador = Tokenizer(models.WordLevel(vocabulario, unk_token="[UNK]"))
        tokenizador.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizador.add_special_tokens(["<|im_start|>"])
        with tempfile.TemporaryDirectory() as pasta:
            (Path(pasta) / "tokenizer.json").write_text(tokenizador.to_str(), encoding="utf-8")
            comum = visao.carregar_tokenizador_texto_comum(pasta)
            texto = "<|im_start|> a <|image_pad|> a"
            self.assertEqual(comum.encode(texto).ids, tokenizador.encode(texto).ids)
            self.assertNotIn("vision", json.dumps(json.loads(comum.to_str())["added_tokens"]))

        def nunca() -> visao.IdsVisao:
            """@return Nunca. @throws AssertionError sempre. @llmdoc O prompt de texto não pede os IDs de visão."""
            raise AssertionError("IDs de visão pedidos num prompt de texto")

        mensagens = [{"role": "user", "content": "x <|image_pad|> y"}]
        prompt = visao.montar_ids_prompt(mensagens, renderizar_falso, codificar_texto_comum, codificar_texto_comum,
                                         nunca)
        self.assertEqual(prompt.imagens, ())

    def test_simulado_recusa_imagem_com_400_sem_erro_do_motor(self):
        """`MotorSimulado.gerar` direto com imagem: evento de recusa (`pedido_invalido`), motor fora de `erro`."""
        motor = MotorSimulado(escala_tempo=0)
        eventos = list(motor.gerar({"id": "s", "mensagens": [{"papel": "user", "conteudo": [
            {"tipo": "imagem", "imagem": preparada(256, 256)}]}], "max_tokens": 5, "parar": []}))
        self.assertTrue(eventos[-1].get("pedido_invalido"), eventos[-1])
        self.assertEqual(eventos[-1].get("recusa"), "visao_ausente")
        self.assertNotEqual(motor.estado()["estado"], "erro")


class TransporteSecoes(tl.tmr.TransporteTCP):
    """Transporte TCP dos testes com a seção de memória dos pixels em memória do processo.

    @llmdoc Guarda o conteúdo de cada seção criada e quais foram fechadas.
    """

    def __init__(self, residente) -> None:
        """Transporte TCP e registro das seções. @param residente residente falso. @return None @llmdoc Construtor."""
        super().__init__(residente)
        self.secoes, self.fechadas, self.falhar = {}, [], False

    def criar_secao_memoria(self, nome: str, partes: list[bytes]) -> SecaoMemoria:
        """Guarda as partes como a seção do Windows guardaria.

        @param nome nome da seção. @param partes bytes de cada imagem.
        @return SecaoMemoria com os deslocamentos alinhados.
        @throws OSError com `falhar` ligado (como o CreateFileMappingW sem espaço no arquivo de paginação).
        @llmdoc Mesmos deslocamentos do transporte Win32.
        """
        if self.falhar:
            raise OSError("CreateFileMappingW falhou: sem espaço no arquivo de paginação (simulado)")
        deslocamentos, _tamanho = deslocamentos_alinhados([len(parte) for parte in partes])
        self.secoes[nome] = list(partes)
        return SecaoMemoria(nome, deslocamentos, lambda: self.fechadas.append(nome))


class TokenizadorFalsoVisao(tl.tmr.TokenizadorFalso):
    """Tokenizador falso com `preparar_prompt` (o caminho com imagem do `TokenizadorCheckpoint`).

    @llmdoc Um ID por caractere, como o falso de texto; imagens expandidas por `visao.montar_ids_prompt`.
    """

    def preparar_prompt(self, mensagens, *, variaveis_template=None, ferramentas=None, prefixo_resposta=""):
        """IDs com as imagens expandidas.

        @param mensagens mensagens do template. @param variaveis_template ignoradas. @param ferramentas ignoradas.
        @param prefixo_resposta começo forçado.
        @return visao.PromptTokenizado
        @llmdoc Mesmo texto do `ids_prompt` do falso (`<papel>` e conteúdo) com o trio por imagem.
        """
        return visao.montar_ids_prompt(mensagens, renderizar_falso, codificar_texto_comum, codificar_texto_comum,
                                       IDS_VISAO, ferramentas, prefixo_resposta)

    def ids_prompt(self, mensagens, *, variaveis_template=None, ferramentas=None, prefixo_resposta=""):
        """IDs do prompt; com imagem, os de `preparar_prompt` (como o `TokenizadorCheckpoint`).

        @param mensagens mensagens do template. @param variaveis_template variáveis. @param ferramentas ferramentas.
        @param prefixo_resposta começo forçado.
        @return list[int]
        @llmdoc Texto puro segue o falso de texto; o caminho da contagem com imagem passa por aqui.
        """
        if any(isinstance(mensagem.get("content"), list) for mensagem in mensagens):
            return self.preparar_prompt(mensagens, variaveis_template=variaveis_template, ferramentas=ferramentas,
                                        prefixo_resposta=prefixo_resposta).ids
        return super().ids_prompt(mensagens, variaveis_template=variaveis_template, ferramentas=ferramentas,
                                  prefixo_resposta=prefixo_resposta)


class TestesMotorRealImagem(tl.TestesMotorRealLote):
    """MotorReal em lote com imagem contra o residente falso em lote.

    @llmdoc Herda o preparo do `TestesMotorRealLote`; os testes herdados são desligados no fim do módulo.
    """

    def criar_imagem(self, limite: int | None) -> MotorReal:
        """MotorReal de 2 vagas com o prefixo por vaga e `imagem_linhas_max` no manifesto do perfil.

        @param limite N, ou None sem a opção.
        @return MotorReal
        @llmdoc Transporte com seções e tokenizador falso com imagens.
        """
        argv = tl.argv_lote_base(131072) + (["imagem_linhas_max=%d" % limite] if limite else [])
        perfis = {"2": tl.gravar_perfil(self.pasta, 2, 131072, argv=argv, prefixo="vaga")}
        motor = MotorReal(compartilhado=str(self.registro), argv=list(tl.tmr.ARGV_SESSAO_KV_262K),
                          diretorio_trocas=str(self.pasta / "trocas"), transporte=TransporteSecoes(self.residente),
                          trava_gpu=TravaGPU(self.caminho_trava), liberar_apos_ocioso_s=None,
                          tokenizador=TokenizadorFalsoVisao(), vagas=2, perfis_vagas=perfis)
        self.motores.append(motor)
        return motor

    @staticmethod
    def pedido(imagem: visao.ImagemPreparada, texto: str) -> dict:
        """Pedido com uma imagem e texto.

        @param imagem imagem. @param texto texto depois dela.
        @return dict pedido do contrato.
        @llmdoc Texto longo para passar da guarda de 2048.
        """
        return {"id": "img", "mensagens": [{"papel": "user", "conteudo": [
            {"tipo": "texto", "texto": "x" * 50}, {"tipo": "imagem", "imagem": imagem},
            {"tipo": "texto", "texto": texto}]}], "max_tokens": 20, "parar": []}

    def test_sem_opcao_recusa_antes_da_troca(self):
        """Perfil sem `imagem_linhas_max`: 400 `visao_ausente` na conferência, sem abrir troca."""
        motor = self.criar_imagem(None)
        with self.assertRaises(PedidoInvalido) as recusa:
            motor.conferir_pedido(self.pedido(preparada(256, 256), "a"))
        self.assertEqual(recusa.exception.recusa, "visao_ausente")
        self.assertEqual(self.residente.trocas, [])

    def test_acima_do_limite_recusa(self):
        """Mais tokens de imagem que N: 400 `imagem_excedida`."""
        motor = self.criar_imagem(32)
        with self.assertRaises(PedidoInvalido) as recusa:
            motor.conferir_pedido(self.pedido(preparada(256, 256), "a"))
        self.assertEqual(recusa.exception.recusa, "imagem_excedida")

    def test_envia_linha_imagem_e_publica_os_pixels(self):
        """Linha `imagem` depois do `entrou` com a fonte `pixels`; seção com o BF16 da imagem e fechada no fim."""
        motor = self.criar_imagem(4096)
        imagem = preparada(256, 256, 3)
        eventos = list(motor.gerar(self.pedido(imagem, "y" * 4200)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        linhas = self.residente.trocas[0]["linhas"]
        indice = next(i for i, l in enumerate(linhas) if l.startswith("entrar"))
        partes = linhas[indice + 1].split()
        inicio = len("<user>") + 50 + 1
        self.assertEqual(partes[:7], ["imagem", partes[1], str(inicio), "1", "8", "8", "%x" % imagem.hash_inteiro])
        self.assertEqual((partes[7], partes[9], partes[10]), ("pixels", "0", str(256 * 1536 * 2)))
        transporte = motor._obter_transporte()
        self.assertEqual(transporte.secoes[partes[8]], [imagem.bytes_bf16()])
        self.assertEqual(transporte.fechadas, [partes[8]])
        self.assertTrue(linhas[indice + 2].startswith("bloco "))

    def test_contagem_e_limites_sem_opcao_recusam(self):
        """Sem `imagem_linhas_max`, `contar_tokens` e `limites_imagem` recusam `visao_ausente`, como a geração."""
        motor = self.criar_imagem(None)
        with self.assertRaises(PedidoInvalido) as recusa:
            motor.contar_tokens(self.pedido(preparada(256, 256), "a")["mensagens"])
        self.assertEqual(recusa.exception.recusa, "visao_ausente")
        with self.assertRaises(PedidoInvalido) as recusa:
            motor.limites_imagem()
        self.assertEqual(recusa.exception.recusa, "visao_ausente")
        self.assertEqual(self.residente.trocas, [])

    def test_contagem_acima_do_limite_recusa(self):
        """Acima de N, `contar_tokens` recusa `imagem_excedida`; `limites_imagem` dá (N, contexto por vaga)."""
        motor = self.criar_imagem(32)
        with self.assertRaises(PedidoInvalido) as recusa:
            motor.contar_tokens(self.pedido(preparada(256, 256), "a")["mensagens"])
        self.assertEqual(recusa.exception.recusa, "imagem_excedida")
        self.assertEqual(motor.limites_imagem(), (32, 131072))
        self.assertEqual(self.residente.trocas, [])

    def test_tres_rotas_pela_fila_real(self):
        """Pela `FilaMultiplexada` (o objeto que as rotas recebem no servidor): imagem aceita nas três rotas."""
        motor = self.criar_imagem(4096)
        fila = FilaMultiplexada(motor, tl.RegistroMemoria())
        rotas = RotasFalsas()
        anthropic.registrar_rotas(rotas)
        openai.registrar_rotas(rotas)
        dados = png(256, 256, 6)
        mensagens = [{"role": "user", "content": [{"type": "text", "text": "x" * 50}, bloco_imagem(dados),
                                                  {"type": "text", "text": "y" * 4200}]}]
        contagem = chamar(rotas, "/v1/messages/count_tokens", {"model": "m", "messages": mensagens}, fila)
        self.assertEqual(contagem["status"], 200, contagem)
        self.assertEqual(contagem["json"]["input_tokens"],
                         len("<user>") + 50 + 1 + 64 + 1 + 4200 + len("<assistant>"))
        resposta = chamar(rotas, "/v1/messages", {"model": "m", "max_tokens": 20, "messages": mensagens}, fila)
        self.assertEqual(resposta["status"], 200, resposta)
        url = "data:image/png;base64," + b64(dados)
        resposta = chamar(rotas, "/v1/chat/completions", {"model": "m", "max_tokens": 20, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "x" * 50},
                                         {"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "y" * 4200}]}]}, fila)
        self.assertEqual(resposta["status"], 200, resposta)
        imagens = [linha for troca in self.residente.trocas for linha in troca["linhas"] if linha.startswith("imagem ")]
        self.assertEqual(len(imagens), 2)

    def test_falha_da_secao_so_derruba_a_requisicao(self):
        """Falha ao criar a seção dos pixels: `erro` só daquela requisição; o motor não vai a `erro` e segue."""
        motor = self.criar_imagem(4096)
        transporte = motor._obter_transporte()
        transporte.falhar = True
        eventos = list(motor.gerar(self.pedido(preparada(256, 256, 3), "y" * 4200)))
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertIn("could not publish the image pixels", eventos[-1]["mensagem"])
        self.assertNotEqual(motor.estado()["estado"], "erro")
        transporte.falhar = False
        eventos = list(motor.gerar(self.pedido(preparada(256, 256, 4), "y" * 4200)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])


for _nome in [n for n in dir(tl.TestesMotorRealLote) if n.startswith("test_")]:
    if _nome not in vars(TestesMotorRealImagem):
        setattr(TestesMotorRealImagem, _nome, None)


if __name__ == "__main__":
    unittest.main()
