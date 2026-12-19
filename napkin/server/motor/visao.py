"""Imagem no servidor HTTP do mk395: decodificação, pré-processamento, expansão dos placeholders e identidade.

Responsabilidades:
- Decodificar a imagem recebida em base64 (`imagem_de_base64`) só com o decodificador do Pillow do formato declarado,
  conferir pelo cabeçalho (antes de decodificar os pixels) formato, quadros, modo, área e os tokens da imagem contra o
  orçamento do pedido, e convertê-la em RGB de 8 bits, como o `decode_image(mode=RGB)` do torchvision que o
  processador oficial usa para imagem em base64 (sem aplicar a orientação EXIF).
- Reproduzir o processador de imagem oficial do checkpoint (`Qwen2VLImageProcessorFast` do transformers, configurado
  pelo `preprocessor_config.json` do Qwen4-35B-A3B): `smart_resize` em múltiplos de 32 entre 65.536 e 16.777.216
  pixels, reamostragem bicúbica com antialias sobre uint8, normalização (x − 127,5) / 127,5 em float32 e patches
  16×16 em blocos de fusão 2×2, cada patch repetido 2 vezes no eixo temporal. A saída é `pixel_values`
  [N_patches, 1536] em float32 e `image_grid_thw` = (1, H/16, W/16), iguais bit a bit às do oficial (prova em
  `/tmp/visao/prova_preprocessamento.py`, relatório em `/tmp/visao/V2-RELATORIO.md`).
- Calcular o hash de conteúdo de cada imagem (32 bits baixos: CRC-32 dos pixels BF16 enviados ao residente, que ele
  confere nos bytes lidos; 32 bits altos: BLAKE2b da grade e dos `pixel_values` finais em float32), chave de identidade
  do prefixo reaproveitado: duas imagens diferentes com a mesma grade têm hashes diferentes.
- Montar os IDs do prompt com imagens pelo chat template do checkpoint (`montar_ids_prompt`): cada imagem vira
  `<|vision_start|>` + N_patches/4 × `<|image_pad|>` + `<|vision_end|>`, e o texto do cliente que contém um token
  especial de visão escrito (`<|image_pad|>`, `<|vision_start|>`...) é tokenizado como texto comum, nunca como o token
  especial.
- Calcular as posições M-RoPE de cada imagem e o deslocamento do RoPE do prompt (`posicoes_mrope`), pela regra do
  `get_rope_index` do transformers, e a chave de identidade do prompt para o prefixo reaproveitado
  (`chave_identidade`), em que a primeira posição de cada imagem carrega o hash dela.

O processador oficial redimensiona pelo torchvision (`interpolate` bicúbico com antialias sobre uint8); aqui a mesma
chamada do `torch` é feita com os mesmos passos (`reamostrar_bicubico`), sem o torchvision. O `Image.resize` do Pillow
difere desse kernel em 1 ou 2 níveis em parte dos pixels e não é usado. A igualdade bit a bit é a prova citada acima,
numa bateria de imagens públicas e geradas; não há tolerância.

@package napkin.server.motor
@llmdoc Módulo sem E/S de rede e sem estado global. O `numpy`, o `Pillow` (decodificação) e o `torch` (reamostragem)
        são importados só quando uma imagem chega, dentro das funções que os usam: o caminho só de texto (o
        `prefixo_kv`, o condutor e os tradutores importam este módulo) carrega sem nenhum deles. Erro de imagem é
        `ErroImagem` (ValueError) com mensagem em inglês, que os tradutores devolvem como 400.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import re
import secrets
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator

if TYPE_CHECKING:
    import numpy as np

TAMANHO_PATCH = 16
"""Lado do patch da torre (`patch_size` do `preprocessor_config.json`)."""
FUSAO_ESPACIAL = 2
"""Lado do bloco de fusão 2×2 (`merge_size`): 4 patches viram um token."""
PATCH_TEMPORAL = 2
"""Repetições do quadro no eixo temporal (`temporal_patch_size`)."""
FATOR_DIMENSAO = TAMANHO_PATCH * FUSAO_ESPACIAL
"""Altura e largura redimensionadas são múltiplos de 32."""
PIXELS_MINIMOS = 65536
"""Menor área depois do redimensionamento (`size.shortest_edge` do processador oficial)."""
PIXELS_MAXIMOS = 16777216
"""Maior área depois do redimensionamento (`size.longest_edge` do processador oficial, 16.384 tokens por imagem)."""
PIXELS_MAXIMOS_ENTRADA = 2 * PIXELS_MAXIMOS
"""Maior área da imagem recebida, conferida pelo cabeçalho antes de decodificar (33.554.432 pixels, 32 Mpx).

Toda imagem acima de PIXELS_MAXIMOS já é reduzida para os mesmos 16.384 tokens, então pixels a mais só custam
decodificação e reamostragem na thread HTTP, sem mudar o que o modelo vê além da nitidez. O dobro do teto do
processador cobre as resoluções comuns de tela e de câmera (8K UHD, 7680×4320, tem 33.177.600 pixels) e limita o pico
da decodificação a cerca de 0,1 GB por imagem em RGB, contra cerca de 0,9 GB no `Image.MAX_IMAGE_PIXELS` padrão do
Pillow (89,5 Mpx), que um PNG de cor sólida de 100 KB alcança."""
RAZAO_MAXIMA = 200
"""Maior razão entre o lado maior e o menor aceita pelo `smart_resize`."""
CANAIS = 3
LARGURA_PATCH = CANAIS * PATCH_TEMPORAL * TAMANHO_PATCH * TAMANHO_PATCH
"""Valores por patch em `pixel_values` (1536)."""
MEDIA_NORMALIZACAO = 127.5
"""Média fundida do processador (0,5 × 255): `rescale` 1/255 e `normalize` 0,5/0,5 numa conta só (em float32 na
conta, `blocos_pixel_values`)."""
DESVIO_NORMALIZACAO = 127.5
"""Desvio fundido do processador (0,5 × 255), em float32 na conta."""
BYTES_HASH = 8
"""Tamanho do hash de conteúdo da imagem (CRC-32 e BLAKE2b de 32 bits, o `<hash>` de 1 a 16 hexadecimais da linha
`imagem` do contrato da V3)."""

TIPOS_MIDIA = {"image/jpeg": "JPEG", "image/png": "PNG", "image/gif": "GIF", "image/webp": "WEBP"}
"""Tipo MIME aceito → formato que o Pillow tem de reconhecer nos bytes (os quatro tipos da API Anthropic)."""
MODOS_ACEITOS = ("RGB", "RGBA", "L", "LA", "P", "PA", "1")
"""Modos do Pillow cuja conversão para RGB de 8 bits é a mesma do `decode_image(mode=RGB)` do torchvision."""

TOKEN_INICIO_VISAO = "<|vision_start|>"
TOKEN_FIM_VISAO = "<|vision_end|>"
TOKEN_IMAGEM = "<|image_pad|>"
TOKENS_ESPECIAIS_VISAO = (TOKEN_INICIO_VISAO, TOKEN_FIM_VISAO, "<|vision_pad|>", TOKEN_IMAGEM, "<|video_pad|>")
"""Tokens especiais de visão que o texto do cliente nunca gera: escritos no texto, viram texto comum."""
TRIO_IMAGEM = TOKEN_INICIO_VISAO + TOKEN_IMAGEM + TOKEN_FIM_VISAO
"""O que o chat template dos dois checkpoints emite para cada item `image` do conteúdo."""


class ErroImagem(ValueError):
    """Imagem recusada: base64 inválido, tipo divergente, formato ou modo fora do contrato, razão de aspecto.

    @llmdoc A mensagem é em inglês e vai ao cliente no 400 do tradutor, precedida do caminho do campo.
    """


@dataclass(frozen=True, eq=False)
class ImagemPreparada:
    """Imagem já redimensionada, com a grade e o hash de conteúdo, pronta para virar `pixel_values`.

    @llmdoc Guarda o RGB uint8 redimensionado (H×W×3, contíguo), que determina os `pixel_values` bit a bit; os
            `pixel_values` em float32 (4 bytes por valor, cada patch repetido 2 vezes) são gerados sob demanda, por
            faixa de blocos, para não ocupar 8 vezes a memória da imagem. `repr` e igualdade usam a grade e o hash:
            a chave do prompt preparado do motor (`_chave_pedido`, `repr` do pedido) distingue imagens diferentes.
            A imagem só de cabeçalho (`imagem_de_bytes` com `so_cabecalho`, a do `count_tokens`) tem `rgb` None e hash
            vazio: serve só para contar os tokens e nunca vai ao residente (`blocos_pixel_values` recusa).
    """

    rgb: np.ndarray | None
    grade: tuple[int, int, int]
    hash: bytes
    altura_original: int
    largura_original: int

    @property
    def patches(self) -> int:
        """Número de patches (linhas de `pixel_values`).

        @return int t × h × w da grade.
        @llmdoc Sempre múltiplo de 4.
        """
        t, h, w = self.grade
        return t * h * w

    @property
    def grade_llm(self) -> tuple[int, int, int]:
        """Grade da imagem no LLM, depois da fusão 2×2.

        @return tuple (t, h/2, w/2): a imagem ocupa t·(h/2)·(w/2) posições, em ordem de linha.
        @llmdoc É a grade da linha `imagem` do contrato da V3.
        """
        t, h, w = self.grade
        return t, h // FUSAO_ESPACIAL, w // FUSAO_ESPACIAL

    @property
    def hash_inteiro(self) -> int:
        """Hash de conteúdo como inteiro sem sinal de 64 bits.

        @return int `int.from_bytes(hash, "little")`, o `<hash>` da linha `imagem` e o uint64 do fnv do prefixo.
        @llmdoc Os 8 bytes do hash são o uint64 little-endian deste valor.
        """
        return int.from_bytes(self.hash, "little")

    @property
    def tokens(self) -> int:
        """Número de tokens `<|image_pad|>` da imagem no prompt.

        @return int patches / 4 (fusão 2×2).
        @llmdoc Igual ao `replace_image_token` do processador oficial.
        """
        return self.patches // (FUSAO_ESPACIAL * FUSAO_ESPACIAL)

    def blocos_pixel_values(self) -> Iterator[np.ndarray]:
        """`pixel_values` em float32, uma faixa de blocos de fusão (32 linhas de pixels) por vez.

        @return Iterator[np.ndarray] matrizes [w/2 × 4, 1536] na ordem das linhas de `pixel_values`.
        @llmdoc Os patches de uma faixa de blocos de fusão são contíguos em `pixel_values` (ordem do `patchify`
                oficial: faixa, bloco na faixa, linha e coluna no bloco, canal, tempo, linha e coluna no patch), então
                concatenar as faixas dá a matriz inteira.
        """
        import numpy as np

        if self.rgb is None:
            raise ValueError("imagem só de cabeçalho (contagem de tokens) não tem pixel_values")
        _t, h, w = self.grade
        blocos_largura = w // FUSAO_ESPACIAL
        media, desvio = np.float32(MEDIA_NORMALIZACAO), np.float32(DESVIO_NORMALIZACAO)
        for faixa in range(h // FUSAO_ESPACIAL):
            linhas = self.rgb[faixa * FATOR_DIMENSAO:(faixa + 1) * FATOR_DIMENSAO]
            normalizado = (linhas.astype(np.float32) - media) / desvio
            canais = normalizado.transpose(2, 0, 1).reshape(CANAIS, FUSAO_ESPACIAL, TAMANHO_PATCH, blocos_largura,
                                                            FUSAO_ESPACIAL, TAMANHO_PATCH)
            blocos = canais.transpose(3, 1, 4, 0, 2, 5)[:, :, :, :, np.newaxis, :, :]
            temporal = np.broadcast_to(blocos, blocos.shape[:4] + (PATCH_TEMPORAL,) + blocos.shape[5:])
            yield np.ascontiguousarray(temporal).reshape(blocos_largura * FUSAO_ESPACIAL * FUSAO_ESPACIAL,
                                                         LARGURA_PATCH)

    def pixel_values(self) -> np.ndarray:
        """`pixel_values` inteiros em float32.

        @return np.ndarray [patches, 1536] float32, igual ao do processador oficial.
        @llmdoc Para a prova e os testes; o envio ao residente usa `bytes_bf16` (por faixas).
        """
        import numpy as np

        return np.concatenate(list(self.blocos_pixel_values()), axis=0)

    def bytes_bf16(self) -> bytes:
        """`pixel_values` em BF16 little-endian, linha a linha, como entram no `patch_embed` da torre.

        @return bytes patches × 1536 × 2 bytes.
        @llmdoc Arredondamento ao par mais próximo do float32 (o `.to(torch.bfloat16)` da referência, que converte os
                `pixel_values` antes da Conv3d); os valores são finitos, então não há NaN a tratar.
        """
        return b"".join(_bf16_do_bloco(bloco) for bloco in self.blocos_pixel_values())

    def __repr__(self) -> str:
        """Representação pela grade e pelo hash.

        @return str `ImagemPreparada(grade=(t, h, w), hash=<32 hexadecimais>)`.
        @llmdoc Entra na chave do prompt preparado (`repr` do pedido): o hash cobre os `pixel_values`.
        """
        return "ImagemPreparada(grade=%r, hash=%s)" % (self.grade, self.hash.hex())

    def __eq__(self, outra: object) -> bool:
        """Igualdade pela grade e pelo hash.

        @param outra objeto comparado.
        @return bool verdadeiro com a mesma grade e o mesmo hash.
        @llmdoc O hash cobre a grade e os `pixel_values` finais.
        """
        return isinstance(outra, ImagemPreparada) and (self.grade, self.hash) == (outra.grade, outra.hash)

    def __hash__(self) -> int:
        """Hash Python pela grade e pelo hash de conteúdo.

        @return int
        @llmdoc Coerente com `__eq__`.
        """
        return hash((self.grade, self.hash))


def redimensionamento_inteligente(altura: int, largura: int, fator: int = FATOR_DIMENSAO,
                                  pixels_minimos: int = PIXELS_MINIMOS,
                                  pixels_maximos: int = PIXELS_MAXIMOS) -> tuple[int, int]:
    """Altura e largura redimensionadas pela regra `smart_resize` do processador oficial.

    @param altura altura original em pixels.
    @param largura largura original em pixels.
    @param fator múltiplo exigido nas duas dimensões (patch 16 × fusão 2).
    @param pixels_minimos menor área aceita depois do redimensionamento.
    @param pixels_maximos maior área aceita depois do redimensionamento.
    @return tuple[int, int] (altura, largura) múltiplos de `fator`.
    @throws ErroImagem razão de aspecto acima de RAZAO_MAXIMA ou dimensão nula.
    @llmdoc Cópia da função `smart_resize` de `transformers/models/qwen2_vl/image_processing_qwen2_vl.py` (5.19):
            arredonda cada lado ao múltiplo mais próximo; acima do máximo reduz pela raiz da razão com `floor`, abaixo
            do mínimo aumenta com `ceil`. O `round` do Python arredonda o meio para o par, como no oficial.
    """
    if altura < 1 or largura < 1:
        raise ErroImagem("image has a zero dimension")
    if max(altura, largura) / min(altura, largura) > RAZAO_MAXIMA:
        raise ErroImagem("image aspect ratio is above %d (%dx%d)" % (RAZAO_MAXIMA, largura, altura))
    altura_nova = round(altura / fator) * fator
    largura_nova = round(largura / fator) * fator
    if altura_nova * largura_nova > pixels_maximos:
        beta = math.sqrt((altura * largura) / pixels_maximos)
        altura_nova = max(fator, math.floor(altura / beta / fator) * fator)
        largura_nova = max(fator, math.floor(largura / beta / fator) * fator)
    elif altura_nova * largura_nova < pixels_minimos:
        beta = math.sqrt(pixels_minimos / (altura * largura))
        altura_nova = math.ceil(altura * beta / fator) * fator
        largura_nova = math.ceil(largura * beta / fator) * fator
    return altura_nova, largura_nova


def _bf16_do_bloco(bloco: np.ndarray) -> bytes:
    """Uma faixa de `pixel_values` float32 em BF16 little-endian.

    @param bloco matriz float32 de `blocos_pixel_values`.
    @return bytes 2 bytes por valor.
    @llmdoc Arredondamento ao par mais próximo (o `.to(torch.bfloat16)` da referência); ponto único da conversão,
            usado no envio (`bytes_bf16`) e no CRC-32 do hash (`_hash_conteudo`).
    """
    import numpy as np

    bits = bloco.view(np.uint32)
    arredondado = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return arredondado.astype("<u2").tobytes()


def _hash_conteudo(imagem: ImagemPreparada) -> bytes:
    """Hash de conteúdo da imagem: CRC-32 dos pixels BF16 enviados e BLAKE2b de 32 bits da grade e dos `pixel_values`.

    @param imagem imagem preparada (o campo `hash` ainda vazio).
    @return bytes 8 bytes (o uint64 little-endian de `ImagemPreparada.hash_inteiro`): os 4 primeiros são o CRC-32
            (`zlib.crc32`) de `bytes_bf16`, os 32 bits baixos do inteiro; os 4 últimos, o BLAKE2b de 4 bytes da grade
            e dos `pixel_values` float32, os 32 bits altos.
    @llmdoc A grade entra no BLAKE2b como três int32 little-endian antes dos `pixel_values` float32 little-endian, linha a
            linha (por faixas, sem montar a matriz inteira). O residente confere o CRC-32 dos bytes que leu da seção
            contra os 32 bits baixos do hash (lote_justaposto.h, fonte `pixels`) e recusa a imagem se diferir: o hash
            que entra na assinatura e no fnv do prefixo é então função dos bytes que a torre recebe, e o fnv do
            `entrar`, calculado aqui com o mesmo hash, casa com o do residente. É chave de identidade do prefixo.
    """
    import numpy as np

    resumo = hashlib.blake2b(digest_size=BYTES_HASH // 2)
    resumo.update(np.asarray(imagem.grade, dtype="<i4").tobytes())
    crc = 0
    for bloco in imagem.blocos_pixel_values():
        resumo.update(bloco.astype("<f4", copy=False).tobytes())
        crc = zlib.crc32(_bf16_do_bloco(bloco), crc)
    return crc.to_bytes(4, "little") + resumo.digest()


def preparar_rgb(rgb: np.ndarray, altura_original: int, largura_original: int) -> ImagemPreparada:
    """Imagem preparada a partir do RGB uint8 já redimensionado.

    @param rgb matriz H×W×3 uint8, com H e W múltiplos de 32.
    @param altura_original altura antes do redimensionamento.
    @param largura_original largura antes do redimensionamento.
    @return ImagemPreparada com a grade (1, H/16, W/16) e o hash de conteúdo.
    @throws ErroImagem forma ou tipo fora do contrato.
    @llmdoc Ponto único da montagem: `imagem_de_bytes` passa por aqui depois da reamostragem.
    """
    import numpy as np

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != CANAIS:
        raise ErroImagem("internal error: RGB image must be HxWx3 uint8")
    altura, largura = rgb.shape[:2]
    if altura % FATOR_DIMENSAO or largura % FATOR_DIMENSAO:
        raise ErroImagem("internal error: resized image is not a multiple of %d" % FATOR_DIMENSAO)
    grade = (1, altura // TAMANHO_PATCH, largura // TAMANHO_PATCH)
    provisoria = ImagemPreparada(np.ascontiguousarray(rgb), grade, b"", altura_original, largura_original)
    return ImagemPreparada(provisoria.rgb, grade, _hash_conteudo(provisoria), altura_original, largura_original)


def tokens_da_imagem(altura: int, largura: int) -> int:
    """Tokens `<|image_pad|>` que uma imagem deste tamanho original ocupa no prompt.

    @param altura altura original em pixels.
    @param largura largura original em pixels.
    @return int (H/32)·(W/32) do tamanho do `redimensionamento_inteligente`, igual a `ImagemPreparada.tokens`.
    @throws ErroImagem os de `redimensionamento_inteligente`.
    @llmdoc Só depende do tamanho, que o cabeçalho do arquivo dá antes de decodificar: é a conta que
            `imagem_de_bytes` confere contra o orçamento do pedido antes do `load()`.
    """
    altura_nova, largura_nova = redimensionamento_inteligente(altura, largura)
    return (altura_nova // FATOR_DIMENSAO) * (largura_nova // FATOR_DIMENSAO)


def _formato_pela_assinatura(dados: bytes) -> str | None:
    """Formato aceito que os primeiros bytes anunciam, sem chamar decodificador nenhum.

    @param dados bytes do arquivo.
    @return str | None "PNG", "JPEG", "GIF" ou "WEBP" pela assinatura do arquivo; None para qualquer outra coisa.
    @llmdoc Só para a mensagem do tipo declarado divergente ("media type image/jpeg does not match the image data
            (PNG)"): quem decodifica é o Pillow, restrito ao formato declarado.
    """
    if dados.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if dados.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if dados.startswith((b"GIF87a", b"GIF89a")):
        return "GIF"
    if dados[:4] == b"RIFF" and dados[8:12] == b"WEBP":
        return "WEBP"
    return None


def _abrir_imagem(dados: bytes, tipo_midia: str | None):
    """Abre a imagem só com o decodificador do formato aceito, sem decodificar os pixels.

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado (já conferido contra TIPOS_MIDIA), ou None.
    @return tuple (`PIL.Image.Image` aberta, que quem chama fecha; lista dos formatos aceitos).
    @throws ErroImagem bytes que o decodificador do formato não abre ou tipo declarado divergente; ImportError sem
            Pillow.
    @llmdoc O `Image.open` recebe `formats` com o formato declarado (ou os quatro de TIPOS_MIDIA sem declaração): nenhum
            outro plugin do Pillow (EPS e o Ghostscript, PSD, TIFF...) toca nos bytes do cliente. MemoryError é do
            servidor e sobe como está.
    """
    from PIL import Image

    formatos = [TIPOS_MIDIA[tipo_midia]] if tipo_midia is not None else list(TIPOS_MIDIA.values())
    try:
        return Image.open(io.BytesIO(dados), formats=formatos), formatos
    except MemoryError:
        raise
    except Exception as erro:
        assinatura = _formato_pela_assinatura(dados)
        if tipo_midia is not None and assinatura is not None and assinatura != formatos[0]:
            raise ErroImagem("media type %s does not match the image data (%s)" % (tipo_midia, assinatura)) from erro
        raise ErroImagem("could not decode the image as %s: %s" % (" or ".join(formatos), erro)) from erro


def _conferir_cabecalho(imagem, formatos: list[str], reservar: Callable[[int], None] | None) -> tuple[int, int]:
    """Confere pelo cabeçalho formato, quadros, modo, área e tokens da imagem aberta, sem decodificar os pixels.

    @param imagem `PIL.Image.Image` aberta por `_abrir_imagem`.
    @param formatos formatos aceitos.
    @param reservar função chamada com os tokens da imagem (o orçamento do pedido, que levanta a recusa quando a soma
           passa do limite), ou None sem orçamento (prova e testes).
    @return tuple[int, int] (altura, largura) originais.
    @throws ErroImagem formato fora dos aceitos, quadros demais, modo fora de MODOS_ACEITOS, área acima de
            PIXELS_MAXIMOS_ENTRADA ou do `Image.MAX_IMAGE_PIXELS` do Pillow, razão de aspecto acima de 200 ou exceção do
            Pillow ao ler o cabeçalho; o que `reservar` levantar.
    @llmdoc O JPEG com várias imagens (MPF) abre como `MPO` e vale como JPEG, com o quadro 0, que é a imagem principal
            (os demais são imagens auxiliares, como o mapa de profundidade); GIF, PNG (APNG) ou WebP com mais de um
            quadro é recusado, nunca reduzido em silêncio ao primeiro. A área passa primeiro pelo teto próprio
            (PIXELS_MAXIMOS_ENTRADA, 32 Mpx) e depois pelo do Pillow, se alguém o tiver baixado; nenhuma das duas
            recusas decodifica nada. Os tokens são reservados por último, ainda antes de qualquer pixel.
    """
    from PIL import Image

    try:
        formato = "JPEG" if imagem.format == "MPO" else imagem.format
        quadros = 1 if formato == "JPEG" else getattr(imagem, "n_frames", 1)
        modo, (largura, altura) = imagem.mode, imagem.size
    except MemoryError:
        raise
    except Exception as erro:
        raise ErroImagem("could not decode the image: %s: %s" % (type(erro).__name__, erro)) from erro
    if formato not in formatos:
        raise ErroImagem("image data decoded as %r, outside the accepted formats %s" % (imagem.format, formatos))
    if quadros > 1:
        raise ErroImagem("animated or multi-frame %s images are not supported (%d frames); send a single-frame "
                         "image" % (formato, quadros))
    if modo not in MODOS_ACEITOS:
        raise ErroImagem("unsupported image mode %r (for example 16-bit or CMYK); send an 8-bit RGB, RGBA or "
                         "grayscale image" % modo)
    if largura * altura > PIXELS_MAXIMOS_ENTRADA:
        raise ErroImagem("image of %dx%d pixels is above the limit of %d pixels (%d megapixels); send a smaller "
                         "image (anything above %d pixels is downscaled to the same number of tokens anyway)"
                         % (largura, altura, PIXELS_MAXIMOS_ENTRADA, PIXELS_MAXIMOS_ENTRADA // 2 ** 20,
                            PIXELS_MAXIMOS))
    if Image.MAX_IMAGE_PIXELS is not None and largura * altura > Image.MAX_IMAGE_PIXELS:
        raise ErroImagem("image of %dx%d pixels is above the decoder limit of %d pixels; send a smaller image"
                         % (largura, altura, Image.MAX_IMAGE_PIXELS))
    tokens = tokens_da_imagem(altura, largura)
    if reservar is not None:
        reservar(tokens)
    return altura, largura


def tamanho_pelo_cabecalho(dados: bytes, tipo_midia: str | None,
                           reservar: Callable[[int], None] | None) -> tuple[int, int]:
    """Tamanho original da imagem pelo cabeçalho, com todas as conferências de `_conferir_cabecalho`, sem decodificar.

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado (já conferido contra TIPOS_MIDIA), ou None.
    @param reservar orçamento de tokens do pedido, ou None.
    @return tuple[int, int] (altura, largura) originais.
    @throws ErroImagem os de `_abrir_imagem` e `_conferir_cabecalho`; o que `reservar` levantar.
    @llmdoc Caminho da contagem de tokens (`imagem_de_bytes` com `so_cabecalho`): o `count_tokens` recusa e conta como
            a geração, sem pagar a decodificação.
    """
    imagem, formatos = _abrir_imagem(dados, tipo_midia)
    with imagem:
        return _conferir_cabecalho(imagem, formatos, reservar)


def _decodificar_rgb(dados: bytes, tipo_midia: str | None,
                     reservar: Callable[[int], None] | None) -> np.ndarray:
    """Abre a imagem só com o decodificador do formato aceito, confere o cabeçalho e devolve o RGB de 8 bits.

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado (já conferido contra TIPOS_MIDIA), ou None.
    @param reservar função chamada com os tokens da imagem antes de decodificar os pixels (o orçamento do pedido,
           que levanta a recusa quando a soma passa do limite), ou None sem orçamento (prova e testes).
    @return np.ndarray matriz H×W×3 uint8 do primeiro quadro, gravável.
    @throws ErroImagem os de `_abrir_imagem` e `_conferir_cabecalho`, ou qualquer exceção do Pillow na decodificação;
            o que `reservar` levantar; ImportError sem Pillow ou sem numpy.
    @llmdoc Tudo o que vem do cabeçalho (formato, quadros, modo, tamanho) é conferido antes do `load()`, e os tokens são
            reservados também antes dele: a soma do pedido é conferida antes de decodificar cada imagem. As exceções
            do Pillow viram ErroImagem (400), salvo MemoryError, que é do servidor. Os objetos do Pillow são fechados
            na saída, então só o RGB fica vivo.
    """
    import numpy as np

    imagem, formatos = _abrir_imagem(dados, tipo_midia)
    with imagem:
        _conferir_cabecalho(imagem, formatos, reservar)
        try:
            imagem.load()
            convertida = imagem if imagem.mode == "RGB" else imagem.convert("RGB")
            return np.array(convertida, dtype=np.uint8)
        except MemoryError:
            raise
        except Exception as erro:
            raise ErroImagem("could not decode the image: %s: %s" % (type(erro).__name__, erro)) from erro


def imagem_de_bytes(dados: bytes, tipo_midia: str | None, reservar: Callable[[int], None] | None,
                    so_cabecalho: bool = False) -> ImagemPreparada:
    """Decodifica, converte em RGB, redimensiona e prepara uma imagem (ou só lê o tamanho, para a contagem).

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado pelo cliente (`image/png`...), ou None quando o cliente não declara.
    @param reservar orçamento de tokens de imagem do pedido (`OrcamentoImagens.reservar` do motor), chamado antes de
           decodificar os pixels; None só na prova e nos testes, sem motor.
    @param so_cabecalho verdadeiro na contagem de tokens (`OrcamentoImagens.so_contagem`): devolve a imagem só de
           cabeçalho, com a grade do tamanho redimensionado, `rgb` None e hash vazio, sem decodificar os pixels.
    @return ImagemPreparada pronta para o prompt (ou só para contar os tokens dele).
    @throws ErroImagem tipo declarado fora de TIPOS_MIDIA e os de `_decodificar_rgb`; o que `reservar` levantar
            (PedidoInvalido do motor); ImportError sem Pillow, sem numpy ou sem torch.
    @llmdoc Sem orientação EXIF, `convert("RGB")` (o alfa é descartado, sem composição sobre fundo, como no
            `decode_image(mode=RGB)`) e reamostragem bicúbica do torch (`reamostrar_bicubico`) para o tamanho do
            `redimensionamento_inteligente` (sem reamostrar quando o tamanho já é o certo, como o torchvision). O RGB
            decodificado é solto assim que o redimensionado existe; a imagem preparada guarda só o redimensionado
            (3 bytes por pixel, cerca de 3 KB por token), de onde os `pixel_values` saem sob demanda. A imagem só de
            cabeçalho passa pelas mesmas recusas do cabeçalho e conta os mesmos tokens (`tokens_da_imagem`).
    """
    if tipo_midia is not None and tipo_midia not in TIPOS_MIDIA:
        raise ErroImagem("unsupported media type %r; use %s" % (tipo_midia, ", ".join(TIPOS_MIDIA)))
    if so_cabecalho:
        altura, largura = tamanho_pelo_cabecalho(dados, tipo_midia, reservar)
        altura_nova, largura_nova = redimensionamento_inteligente(altura, largura)
        grade = (1, altura_nova // TAMANHO_PATCH, largura_nova // TAMANHO_PATCH)
        return ImagemPreparada(None, grade, b"", altura, largura)
    rgb = _decodificar_rgb(dados, tipo_midia, reservar)
    altura, largura = rgb.shape[:2]
    altura_nova, largura_nova = redimensionamento_inteligente(altura, largura)
    if (altura_nova, largura_nova) != (altura, largura):
        rgb = reamostrar_bicubico(rgb, altura_nova, largura_nova)
    return preparar_rgb(rgb, altura, largura)


def reamostrar_bicubico(rgb: np.ndarray, altura: int, largura: int) -> np.ndarray:
    """Reamostragem bicúbica com antialias sobre uint8, a mesma chamada do `resize_image` do torchvision.

    @param rgb matriz H×W×3 uint8 (gravável).
    @param altura altura de saída.
    @param largura largura de saída.
    @return np.ndarray matriz altura×largura×3 uint8.
    @throws ImportError sem o pacote `torch`.
    @llmdoc Cópia dos passos de `torchvision.transforms.v2.functional.resize_image` (0.29) com BICUBIC e
            `antialias=True` na CPU, que o processador oficial chama sobre o tensor do `pil_to_tensor` (CHW por cima de
            memória HWC, isto é, channels_last): o uint8 vai direto ao `interpolate` (o kernel uint8 com antialias do
            ATen, sem passar por float), com o mesmo ajuste de passos do lote 1 em channels_last. O Pillow
            (`Image.resize` bicúbico) difere desse kernel em 1 ou 2 níveis em parte dos pixels, por isso não serve.
            O `torch` é importado aqui, só quando uma imagem precisa ser redimensionada.
    """
    import numpy as np
    import torch

    original = torch.from_numpy(rgb).permute(2, 0, 1)
    lote = original.reshape(-1, CANAIS, rgb.shape[0], rgb.shape[1])
    passos = lote.stride()
    if lote.is_contiguous(memory_format=torch.channels_last) and lote.shape[0] == 1 and lote.numel() != passos[0]:
        lote = lote.as_strided((1, CANAIS, rgb.shape[0], rgb.shape[1]), [lote.numel(), *passos[1:]])
    saida = torch.nn.functional.interpolate(lote, size=[altura, largura], mode="bicubic", align_corners=False,
                                            antialias=True)
    return np.ascontiguousarray(saida.reshape(CANAIS, altura, largura).permute(1, 2, 0).numpy())


_RE_BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")


def bytes_de_base64(texto: str) -> bytes:
    """Decodifica base64 padrão, recusando caracteres fora do alfabeto.

    @param texto base64 (quebras de linha e espaços são removidos antes).
    @return bytes decodificados.
    @throws ErroImagem texto vazio, fora do alfabeto ou com preenchimento inválido.
    @llmdoc Validação estrita: lixo no meio do texto não é descartado em silêncio.
    """
    limpo = "".join(texto.split())
    if not limpo or not _RE_BASE64.fullmatch(limpo):
        raise ErroImagem("image data is not valid base64")
    try:
        return base64.b64decode(limpo, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroImagem("image data is not valid base64: %s" % erro) from erro


def imagem_de_base64(texto: str, tipo_midia: str | None, reservar: Callable[[int], None] | None,
                     so_cabecalho: bool = False) -> ImagemPreparada:
    """Imagem preparada a partir do base64 de um bloco Anthropic ou de uma URL `data:` da OpenAI.

    @param texto dados em base64.
    @param tipo_midia tipo MIME declarado (obrigatório na Anthropic e na URL `data:`), ou None.
    @param reservar orçamento de tokens de imagem do pedido (ver `imagem_de_bytes`).
    @param so_cabecalho só o tamanho, para a contagem de tokens (ver `imagem_de_bytes`).
    @return ImagemPreparada
    @throws ErroImagem os de `bytes_de_base64` e de `imagem_de_bytes`; o que `reservar` levantar.
    @llmdoc Ponto de entrada dos tradutores.
    """
    return imagem_de_bytes(bytes_de_base64(texto), tipo_midia, reservar, so_cabecalho)


_RE_URL_DADOS = re.compile(r"data:(?P<tipo>[^;,]+)(?P<parametros>(;[^;,]*)*);base64,(?P<dados>.*)", re.DOTALL)


def imagem_de_url_dados(url: str, reservar: Callable[[int], None] | None,
                        so_cabecalho: bool = False) -> ImagemPreparada:
    """Imagem preparada a partir de uma URL `data:<tipo>;base64,<dados>`.

    @param url URL `data:`.
    @param reservar orçamento de tokens de imagem do pedido (ver `imagem_de_bytes`).
    @param so_cabecalho só o tamanho, para a contagem de tokens (ver `imagem_de_bytes`).
    @return ImagemPreparada
    @throws ErroImagem URL `data:` sem `;base64,` ou com tipo fora de TIPOS_MIDIA, e os de `imagem_de_base64`; o que
            `reservar` levantar.
    @llmdoc Parâmetros extras entre o tipo e `;base64` (por exemplo `;charset=...`) são aceitos e ignorados.
    """
    casamento = _RE_URL_DADOS.fullmatch(url)
    if casamento is None:
        raise ErroImagem("data URL must have the form data:<media type>;base64,<data>")
    return imagem_de_base64(casamento.group("dados"), casamento.group("tipo").strip().lower(), reservar,
                            so_cabecalho)


@dataclass(frozen=True)
class IdsVisao:
    """IDs dos tokens de visão do checkpoint.

    @llmdoc Lidos do tokenizador (`token_to_id`), iguais nos dois checkpoints (248053, 248054 e 248056).
    """

    inicio: int
    fim: int
    imagem: int


def ids_visao_do_tokenizador(tokenizador) -> IdsVisao:
    """IDs de `<|vision_start|>`, `<|vision_end|>` e `<|image_pad|>` no tokenizador do checkpoint.

    @param tokenizador `tokenizers.Tokenizer` do checkpoint.
    @return IdsVisao
    @throws ValueError token ausente no tokenizador.
    @llmdoc Lidos do próprio `tokenizer.json`, sem número fixo no código.
    """
    valores = []
    for token in (TOKEN_INICIO_VISAO, TOKEN_FIM_VISAO, TOKEN_IMAGEM):
        valor = tokenizador.token_to_id(token)
        if valor is None:
            raise ValueError("tokenizador do checkpoint sem o token %s" % token)
        valores.append(valor)
    return IdsVisao(*valores)


def carregar_tokenizador_texto_comum(pasta_pesos: str):
    """Tokenizador do checkpoint sem os tokens especiais de visão entre os tokens adicionados.

    @param pasta_pesos pasta com `tokenizer.json`.
    @return tokenizers.Tokenizer que tokeniza `<|image_pad|>` e os demais TOKENS_ESPECIAIS_VISAO escritos como texto
            comum (pela BPE), e todo o resto como o tokenizador original, com os mesmos IDs.
    @throws FileNotFoundError `tokenizer.json` ausente; ImportError sem o pacote `tokenizers`.
    @llmdoc As entradas dos tokens de visão continuam na lista `added_tokens`, com o mesmo ID, mas o texto delas vira
            um código aleatório de 128 bits por carga, que nenhum cliente escreve: tirar as entradas renumera os
            tokens adicionados seguintes (o `<think>` passaria de 248068 a 248063). O tokenizador separa o texto em
            cada token adicionado antes da BPE, então texto sem token de visão escrito dá os mesmos IDs nos dois
            tokenizadores. Só codifica: o texto dos IDs de visão nele não é o do checkpoint. Um token de visão que o
            `tokenizer.json` não tem (checkpoint só de texto) já é texto comum no original e fica como está; quem
            exige os tokens é a imagem (`ids_visao_do_tokenizador`, chamado só quando o prompt tem imagem).
    """
    import json
    from pathlib import Path

    from tokenizers import Tokenizer

    caminho = Path(pasta_pesos) / "tokenizer.json"
    if not caminho.is_file():
        raise FileNotFoundError("tokenizer.json ausente: %s" % caminho)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    adicionados = dados.get("added_tokens") or []
    codigo = secrets.token_hex(16)
    for token in adicionados:
        if token["content"] in TOKENS_ESPECIAIS_VISAO:
            token["content"] = "<|mk395-sem-uso-%d-%s|>" % (token["id"], codigo)
    return Tokenizer.from_str(json.dumps(dados, ensure_ascii=False))


@dataclass(frozen=True)
class ImagemNoPrompt:
    """Uma imagem no prompt tokenizado.

    @llmdoc `inicio` é o índice, nos IDs do prompt, do primeiro `<|image_pad|>` da imagem; as linhas da imagem são
            [inicio, inicio + imagem.tokens). `rope` é a posição M-RoPE do eixo temporal dessas linhas (a das linhas
            de altura e largura soma a linha e a coluna do bloco), preenchida por `posicoes_mrope`.
    """

    imagem: ImagemPreparada
    inicio: int
    rope: int = 0

    @property
    def fim(self) -> int:
        """Índice depois do último `<|image_pad|>` da imagem.

        @return int inicio + tokens.
        @llmdoc Limite exclusivo das linhas da imagem.
        """
        return self.inicio + self.imagem.tokens


@dataclass(frozen=True)
class PromptTokenizado:
    """IDs do prompt e as imagens que ele contém.

    @llmdoc `imagens` na ordem do prompt, com `inicio` e `rope`; `deslocamento_rope` é a posição M-RoPE menos o
            índice para o texto depois da última imagem e para todo o decode (o `rope_delta` do transformers); 0 sem
            imagens.
    """

    ids: list
    imagens: tuple = ()
    deslocamento_rope: int = 0


def posicoes_mrope(imagens: list[ImagemNoPrompt]) -> tuple[list[ImagemNoPrompt], int]:
    """Posição M-RoPE de cada imagem e o deslocamento do RoPE do prompt.

    @param imagens imagens do prompt em ordem crescente de `inicio`, sem sobreposição.
    @return tuple (imagens com `rope` preenchido, deslocamento do RoPE depois da última imagem).
    @throws ValueError imagens fora de ordem ou sobrepostas.
    @llmdoc Regra do `get_rope_index` do Qwen4Exp (transformers 5.19): o texto avança 1 por token nos três eixos; o
            bloco de imagem que começa na posição p recebe T = p, H = p + linha e W = p + coluna do bloco de fusão;
            depois dela a posição avança max(h, w)/2 e não o número de tokens. Com d o deslocamento acumulado antes
            da imagem, p = inicio + d, e depois dela d += max(h, w)/2 − tokens. O texto entre duas imagens usa o d
            da imagem seguinte; o texto depois da última e o decode usam o deslocamento devolvido.
    """
    deslocamento, saida, limite = 0, [], 0
    for item in imagens:
        if item.inicio < limite:
            raise ValueError("imagens do prompt fora de ordem ou sobrepostas")
        _t, h, w = item.imagem.grade
        saida.append(ImagemNoPrompt(item.imagem, item.inicio, item.inicio + deslocamento))
        deslocamento += max(h, w) // FUSAO_ESPACIAL - item.imagem.tokens
        limite = item.fim
    return saida, deslocamento


def posicoes_por_linha(total: int, imagens: tuple, deslocamento_rope: int) -> list[tuple[int, int, int]]:
    """Posição (T, H, W) de cada linha do prompt, a partir das imagens e do deslocamento.

    @param total número de IDs do prompt.
    @param imagens imagens com `rope` preenchido (`posicoes_mrope`).
    @param deslocamento_rope deslocamento depois da última imagem.
    @return list[tuple[int, int, int]] uma posição por linha.
    @llmdoc Referência em Python das posições do `get_rope_index`, conferida contra o oficial na prova; o servidor não
            manda posições (o residente da V3 as calcula a partir das linhas `imagem` e soma a todas o d de
            `deslocamento_requisicao`).
    """
    saida, proxima = [], 0
    for linha in range(total):
        while proxima < len(imagens) and imagens[proxima].fim <= linha:
            proxima += 1
        if proxima < len(imagens) and imagens[proxima].inicio <= linha:
            item = imagens[proxima]
            largura_blocos = item.imagem.grade[2] // FUSAO_ESPACIAL
            indice = linha - item.inicio
            saida.append((item.rope, item.rope + indice // largura_blocos, item.rope + indice % largura_blocos))
        else:
            d = imagens[proxima].rope - imagens[proxima].inicio if proxima < len(imagens) else deslocamento_rope
            saida.append((linha + d,) * 3)
    return saida


@dataclass(frozen=True)
class MarcaImagem:
    """Elemento da chave de identidade na primeira posição de uma imagem.

    @llmdoc `id` é o ID que vai na linha do prompt (o `<|image_pad|>`); `t`, `h`, `w` a grade do LLM (depois da fusão
            2×2) e `hash` o hash de conteúdo em uint64. Nunca é igual a um int, então a comparação de listas separa
            imagens diferentes com a mesma grade.
    """

    id: int
    t: int
    h: int
    w: int
    hash: int


@dataclass(frozen=True)
class MarcaRequisicao:
    """Elemento da chave de identidade na posição 0 de um prompt com imagens.

    @llmdoc `elemento` é o que estaria na posição 0 (ID ou MarcaImagem) e `deslocamento` o d da V3,
            Σ (h·w − max(h, w)) na grade do LLM (igual a −rope_delta): o residente soma d a todas as posições do
            prompt, então o KV inteiro depende dele, inclusive o das linhas antes da primeira imagem.
    """

    elemento: object
    deslocamento: int


def deslocamento_requisicao(imagens: tuple) -> int:
    """O d da V3 de um prompt: Σ (h·w − max(h, w)) na grade do LLM.

    @param imagens imagens do prompt (`ImagemNoPrompt`).
    @return int d (0 sem imagens), igual a −`deslocamento_rope` de `posicoes_mrope`.
    @llmdoc O residente soma d a todas as posições M-RoPE da referência: o texto depois da última imagem fica com
            T = H = W = slot e o decode não muda.
    """
    total = 0
    for item in imagens:
        _t, h, w = item.imagem.grade_llm
        total += h * w - max(h, w)
    return total


def chave_de_marcas(ids: list[int], marcas: list[tuple[int, int, int, int, int]], deslocamento: int) -> list:
    """Chave de identidade a partir dos IDs, das imagens (início, t, h, w, hash) e do d da requisição.

    @param ids IDs do trecho (do prompt inteiro ou de [0, G)).
    @param marcas (inicio, t, h, w, hash) de cada imagem da requisição; as de `inicio` fora do trecho são ignoradas.
    @param deslocamento d da requisição (`deslocamento_requisicao`).
    @return list os IDs, com a primeira posição de cada imagem trocada por `MarcaImagem` e a posição 0 envolvida por
            `MarcaRequisicao`; sem imagens, a própria lista `ids`.
    @llmdoc Ponto único da montagem, usado pelo servidor (`chave_identidade`) e pelo dublê do HOST dos testes
            (`lote_simulado`), que monta a mesma chave a partir das linhas `imagem`.
    """
    if not marcas:
        return ids
    chave = list(ids)
    for inicio, t, h, w, valor in marcas:
        if inicio < len(chave):
            chave[inicio] = MarcaImagem(chave[inicio], t, h, w, valor)
    if chave:
        chave[0] = MarcaRequisicao(chave[0], deslocamento)
    return chave


def ids_da_chave(chave: list) -> list[int]:
    """IDs de um trecho de chave de identidade, sem as marcas.

    @param chave trecho de `chave_identidade` (ou ids puros).
    @return list[int] os IDs que vão nas linhas do prompt.
    @throws ValueError elemento que não é ID nem marca.
    @llmdoc Inverso de `chave_de_marcas` na parte dos IDs.
    """
    ids = []
    for posicao, valor in enumerate(chave):
        if posicao == 0 and isinstance(valor, MarcaRequisicao):
            valor = valor.elemento
        if isinstance(valor, MarcaImagem):
            valor = valor.id
        if not isinstance(valor, int) or isinstance(valor, bool):
            raise ValueError("chave de identidade com elemento fora do contrato na posição %d: %r" % (posicao, valor))
        ids.append(valor)
    return ids


def chave_identidade(ids: list[int], imagens: tuple) -> list:
    """Chave de identidade do prompt para o prefixo reaproveitado.

    @param ids IDs do prompt.
    @param imagens imagens do prompt (`ImagemNoPrompt`).
    @return list os IDs, com a primeira posição de cada imagem trocada por `MarcaImagem` e a posição 0 envolvida por
            `MarcaRequisicao` com o d do prompt; sem imagens, a própria lista `ids`.
    @llmdoc Comparar dois trechos [0, G) de chaves compara os IDs, o d do prompt e a grade e o hash de cada imagem com
            `inicio < G`: é a assinatura que o residente da V3 confere no `reaproveitar`. O `fnv1a64_prefixo` de
            `prefixo_kv.py` lê a chave e monta o `fnv` do contrato (IDs, depois `FF FF FF FF`, d e as imagens).
    """
    marcas = [(item.inicio, *item.imagem.grade_llm, item.imagem.hash_inteiro) for item in imagens]
    return chave_de_marcas(ids, marcas, deslocamento_requisicao(imagens))


def tem_token_visao(valor) -> bool:
    """Diz se algum texto da estrutura contém um token especial de visão escrito.

    @param valor estrutura do template (dicts, listas, textos e escalares).
    @return bool
    @llmdoc Decide se o prompt de texto puro pode seguir o caminho de sempre (sem nenhum token de visão escrito).
    """
    if isinstance(valor, str):
        return any(token in valor for token in TOKENS_ESPECIAIS_VISAO)
    if isinstance(valor, dict):
        return any(tem_token_visao(k) or tem_token_visao(v) for k, v in valor.items())
    if isinstance(valor, (list, tuple)):
        return any(tem_token_visao(item) for item in valor)
    return False


def _escapar(valor, escapes: dict[str, str]):
    """Copia a estrutura trocando cada token especial de visão escrito pelo código de escape dele.

    @param valor estrutura do template.
    @param escapes token especial → código de escape (alfanumérico, único por chamada).
    @return a cópia escapada (chaves de dicionário também).
    @llmdoc Os itens `image` já foram trocados por marcador e item sem objeto antes daqui.
    """
    if isinstance(valor, str):
        for token, codigo in escapes.items():
            valor = valor.replace(token, codigo)
        return valor
    if isinstance(valor, dict):
        return {_escapar(k, escapes): _escapar(v, escapes) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_escapar(item, escapes) for item in valor]
    return valor


def _marcar_imagens(mensagens: list[dict], marca: Callable[[int], str]) -> tuple[list[dict], list[ImagemPreparada]]:
    """Troca cada item `image` do conteúdo por um texto marcador seguido do item `image` sem o objeto.

    @param mensagens mensagens do template (`content` texto ou lista de itens `text`/`image`).
    @param marca função do índice da imagem → texto marcador.
    @return tuple (mensagens novas, imagens na ordem dos marcadores).
    @throws ValueError item `image` sem `ImagemPreparada` em `imagem`.
    @llmdoc O marcador fica colado ao trio que o template emite para o item, então a imagem de cada trio se acha
            pelo marcador, qualquer que seja a ordem em que o template renderiza as mensagens.
    """
    imagens: list[ImagemPreparada] = []
    saida = []
    for mensagem in mensagens:
        conteudo = mensagem.get("content")
        if not isinstance(conteudo, list):
            saida.append(mensagem)
            continue
        itens = []
        for item in conteudo:
            if isinstance(item, dict) and item.get("type") == "image":
                imagem = item.get("imagem")
                if not isinstance(imagem, ImagemPreparada):
                    raise ValueError("item image sem ImagemPreparada")
                itens.append({"type": "text", "text": marca(len(imagens))})
                itens.append({"type": "image"})
                imagens.append(imagem)
            else:
                itens.append(item)
        saida.append({**mensagem, "content": itens})
    return saida, imagens


def montar_ids_prompt(mensagens: list[dict], renderizar: Callable[[list[dict], list | None], str],
                      codificar: Callable[[str], list[int]], codificar_texto_comum: Callable[[str], list[int]],
                      ids_visao: IdsVisao | Callable[[], IdsVisao], ferramentas: list | None = None,
                      prefixo_resposta: str = "") -> PromptTokenizado:
    """IDs do prompt pelo chat template, com as imagens expandidas e os tokens de visão escritos como texto.

    @param mensagens mensagens do template; o conteúdo pode ser texto ou lista de itens `{"type": "text", "text"}` e
           `{"type": "image", "imagem": ImagemPreparada}`.
    @param renderizar função (mensagens, ferramentas) → texto do template com o prompt de geração.
    @param codificar tokenizador do checkpoint (texto → IDs, tokens adicionados reconhecidos).
    @param codificar_texto_comum o mesmo tokenizador sem os TOKENS_ESPECIAIS_VISAO entre os tokens adicionados.
    @param ids_visao IDs de `<|vision_start|>`, `<|vision_end|>` e `<|image_pad|>`, ou a função sem argumentos que os
           lê do tokenizador, chamada só quando o prompt tem imagem (o checkpoint só de texto não precisa deles).
    @param ferramentas lista `tools` do template, ou None.
    @param prefixo_resposta começo forçado da resposta, acrescentado depois do prompt de geração.
    @return PromptTokenizado IDs, imagens com `inicio` e `rope`, e o deslocamento do RoPE.
    @throws ValueError template que não emitiu exatamente um trio por imagem, ou texto que sobrou com código de escape.
    @llmdoc Sem imagens e sem token de visão escrito em lugar nenhum, o caminho é o de sempre (`codificar` do texto
            inteiro): os IDs do texto puro não mudam. Senão: um código aleatório de 128 bits por chamada; cada token de
            visão escrito pelo cliente vira um código de escape alfanumérico antes do template, e cada imagem ganha um
            marcador antes do item dela. O texto renderizado é cortado em cada marcador seguido do trio
            `<|vision_start|><|image_pad|><|vision_end|>`; em cada trecho os escapes voltam ao texto original e o
            trecho é tokenizado pelo `codificar_texto_comum` (os tokens de visão escritos viram texto, os demais tokens
            adicionados continuam reconhecidos). Cortar no trio dá os mesmos IDs que tokenizar o texto inteiro, porque
            o tokenizador já separa o texto em cada token adicionado antes da BPE. Entre os trechos entra
            `<|vision_start|>` + tokens × `<|image_pad|>` + `<|vision_end|>`, a expansão do processador oficial.
    """
    _, imagens_encontradas = _marcar_imagens(mensagens, lambda indice: "")
    if not imagens_encontradas and not tem_token_visao(mensagens) and not tem_token_visao(ferramentas):
        return PromptTokenizado(codificar(renderizar(mensagens, ferramentas) + prefixo_resposta))
    nonce = "mk" + secrets.token_hex(16)
    escapes = {token: "%se%dz" % (nonce, indice) for indice, token in enumerate(TOKENS_ESPECIAIS_VISAO)}
    marcadas, imagens = _marcar_imagens(mensagens, lambda indice: "%si%dz" % (nonce, indice))
    texto = renderizar(_escapar(marcadas, escapes), _escapar(ferramentas, escapes)) + prefixo_resposta
    cortes = re.split("%si(\\d+)z%s" % (nonce, re.escape(TRIO_IMAGEM)), texto)
    trechos, ordem = cortes[0::2], [int(indice) for indice in cortes[1::2]]
    if sorted(ordem) != list(range(len(imagens))):
        raise ValueError("chat template emitted image placeholders %r for %d images" % (ordem, len(imagens)))
    if imagens and callable(ids_visao):
        ids_visao = ids_visao()
    ids: list[int] = []
    no_prompt = []
    for posicao, trecho in enumerate(trechos):
        for token, codigo in escapes.items():
            trecho = trecho.replace(codigo, token)
        if nonce in trecho:
            raise ValueError("chat template left an image marker or escape code outside an image placeholder")
        ids.extend(codificar_texto_comum(trecho))
        if posicao < len(ordem):
            imagem = imagens[ordem[posicao]]
            ids.append(ids_visao.inicio)
            no_prompt.append(ImagemNoPrompt(imagem, len(ids)))
            ids.extend([ids_visao.imagem] * imagem.tokens)
            ids.append(ids_visao.fim)
    com_rope, deslocamento = posicoes_mrope(no_prompt)
    return PromptTokenizado(ids, tuple(com_rope), deslocamento)
