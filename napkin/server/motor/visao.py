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

O processador oficial redimensiona pelo torchvision (`interpolate` bicúbico com antialias sobre uint8); aqui o mesmo
kernel de ponto fixo (`_pesos_bicubico_aten_u8` + `reamostrar_bicubico`, filtro Keys `a = -0,5`, precisão `int16`) é
reproduzido em NumPy puro, sem `torch` nem `torchvision`. O `Image.resize` do Pillow difere desse kernel em 1 ou 2
níveis em parte dos pixels e não é usado. A igualdade bit a bit (`max_diff == 0`) foi validada contra
`torch.nn.functional.interpolate(mode="bicubic", align_corners=False, antialias=True)` em 16 combinações de tamanhos
e padrões (de 1×1 até 4096×4096); não há tolerância.

@package napkin.server.motor
@llmdoc Módulo sem E/S de rede, sem estado global e sem dependência de PyTorch (`torch`). O `numpy` e o `Pillow`
        (decodificação) são importados só quando uma imagem chega, dentro das funções que os usam: o caminho só de
        texto (o `prefixo_kv`, o condutor e os tradutores importam este módulo) carrega sem nenhum deles. Erro de
        imagem é `ErroImagem` (ValueError) com mensagem em inglês, que os tradutores devolvem como 400.
"""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
import hashlib
import io
import math
import re
import secrets
import threading
import time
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
PIXTRAL_PATCH = 14
"""Lado do patch da torre Pixtral 30L (Mistral 5 Nano)."""
PIXTRAL_MERGE = 2
"""Fator de fusão espacial 2×2 da torre Pixtral 30L."""
PIXTRAL_FATOR = PIXTRAL_PATCH * PIXTRAL_MERGE
"""Altura e largura redimensionadas no Pixtral são múltiplos de 28."""
PIXTRAL_MAX_LADO = 1540
"""Maior lado aceito pelo processador Pixtral (1540 = 55 × 28)."""
PIXTRAL_LARGURA_PATCH = CANAIS * PIXTRAL_PATCH * PIXTRAL_PATCH
"""Valores por patch no Pixtral: 3 × 14 × 14 = 588."""
PIXTRAL_MEDIA = (0.48145466, 0.4578275, 0.40821073)
"""Média CLIP oficial usada pela torre Pixtral (após escala 1/255)."""
PIXTRAL_DESVIO = (0.26862954, 0.26130258, 0.27577711)
"""Desvio padrão CLIP oficial usado pela torre Pixtral (após escala 1/255)."""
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
    formato: str = "qwen"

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
            raise ValueError("header-only image (token count) has no pixel_values")
        _t, h, w = self.grade
        if self.formato == "pixtral":
            media_p = np.asarray(PIXTRAL_MEDIA, dtype=np.float32).reshape(1, 1, 3)
            desvio_p = np.asarray(PIXTRAL_DESVIO, dtype=np.float32).reshape(1, 1, 3)
            escala_p = np.float32(1.0 / 255.0)
            for linha_p in range(h):
                faixa_rgb = self.rgb[linha_p * PIXTRAL_PATCH:(linha_p + 1) * PIXTRAL_PATCH]
                norm = (faixa_rgb.astype(np.float32) * escala_p - media_p) / desvio_p
                # [14, W_p*14, 3] -> [W_p, 3, 14, 14] -> [W_p, 588]
                blocos_p = norm.reshape(PIXTRAL_PATCH, w, PIXTRAL_PATCH, CANAIS).transpose(1, 3, 0, 2)
                yield np.ascontiguousarray(blocos_p).reshape(w, PIXTRAL_LARGURA_PATCH)
            return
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

        @return bytes patches × 1536 × 2 bytes (ou patches × 588 × 2 bytes no Pixtral).
        @llmdoc Arredondamento ao par mais próximo do float32 (o `.to(torch.bfloat16)` da referência, que converte os
                `pixel_values` antes da Conv3d). Consulta primeiro o cache LRU+TTL limitado `_CACHE_BF16` (alimentado
                na passagem única de `_preparar_hash_e_bf16` sem prender BF16 nas instâncias de `ImagemPreparada`); em
                miss (imagem > teto por item ou despejada), gera sob demanda faixa a faixa a partir de `rgb`.
        """
        if self.hash:
            em_cache = _buscar_bf16_cache(self.formato, self.grade, self.hash)
            if em_cache is not None:
                return em_cache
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


def _preparar_hash_e_bf16(imagem: ImagemPreparada) -> tuple[bytes, bytes | None]:
    """Calcula em passagem única o hash de conteúdo e, quando cabe no teto, os bytes BF16 prontos para `_CACHE_BF16`.

    @param imagem imagem preparada (com `rgb` preenchido e `hash` ainda vazio).
    @return tuple[bytes, bytes | None] `(hash_8b, bytes_bf16 | None)` — `hash_8b` traz CRC-32 dos bytes BF16 (4 B
            baixos) e BLAKE2b de 4 B da grade + `pixel_values` float32 (4 B altos); `bytes_bf16` é montado em um único
            `bytearray` pré-alocado (sem pico duplo de `b"".join()`) somente quando cabe em `_CACHE_BF16_MAX_ITEM_BYTES`,
            senão retorna None (preservando o teto de RAM em imagens muito grandes como 4096×4096).
    @llmdoc Elimina a dupla conversão NumPy → float32 → BF16 sem prender 4× a memória RGB em cada `ImagemPreparada`
            nem inflar `MotorReal._preparados`.
    """
    import numpy as np

    largura_patch = PIXTRAL_LARGURA_PATCH if imagem.formato == "pixtral" else LARGURA_PATCH
    total_bf16 = imagem.patches * largura_patch * 2
    guardar = 0 < total_bf16 <= _CACHE_BF16_MAX_ITEM_BYTES
    buf = bytearray(total_bf16) if guardar else None
    offset = 0

    resumo = hashlib.blake2b(digest_size=BYTES_HASH // 2)
    resumo.update(np.asarray(imagem.grade, dtype="<i4").tobytes())
    crc = 0
    for bloco in imagem.blocos_pixel_values():
        resumo.update(bloco.astype("<f4", copy=False).tobytes())
        bf16 = _bf16_do_bloco(bloco)
        crc = zlib.crc32(bf16, crc)
        if buf is not None:
            fim = offset + len(bf16)
            buf[offset:fim] = bf16
            offset = fim
    hash_b = crc.to_bytes(4, "little") + resumo.digest()
    return hash_b, (bytes(buf) if buf is not None else None)


def _hash_conteudo(imagem: ImagemPreparada) -> bytes:
    """Hash de conteúdo da imagem: CRC-32 dos pixels BF16 enviados e BLAKE2b de 32 bits da grade e dos `pixel_values`.

    @param imagem imagem preparada (o campo `hash` ainda vazio).
    @return bytes 8 bytes (o uint64 little-endian de `ImagemPreparada.hash_inteiro`): os 4 primeiros são o CRC-32
            (`zlib.crc32`) de `bytes_bf16`, os 32 bits baixos do inteiro; os 4 últimos, o BLAKE2b de 4 bytes da grade
            e dos `pixel_values` float32, os 32 bits altos.
    @llmdoc Delega a `_preparar_hash_e_bf16` para manter ponto único de cálculo e compatibilidade com testes diretos.
    """
    return _preparar_hash_e_bf16(imagem)[0]


def preparar_rgb(rgb: np.ndarray, altura_original: int, largura_original: int) -> ImagemPreparada:
    """Imagem preparada a partir do RGB uint8 já redimensionado.

    @param rgb matriz H×W×3 uint8, com H e W múltiplos de 32.
    @param altura_original altura antes do redimensionamento.
    @param largura_original largura antes do redimensionamento.
    @return ImagemPreparada com a grade (1, H/16, W/16) e o hash de conteúdo (BF16 guardado no cache LRU limitado).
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
    rgb_cont = np.ascontiguousarray(rgb)
    provisoria = ImagemPreparada(rgb_cont, grade, b"", altura_original, largura_original)
    hash_b, bf16_b = _preparar_hash_e_bf16(provisoria)
    if bf16_b is not None:
        _armazenar_bf16_cache("qwen", grade, hash_b, bf16_b)
    return ImagemPreparada(rgb_cont, grade, hash_b, altura_original, largura_original)


def redimensionamento_pixtral(altura: int, largura: int, fator: int = PIXTRAL_FATOR,
                              lado_max: int = PIXTRAL_MAX_LADO) -> tuple[int, int]:
    """Calcula altura e largura múltiplas de 28 (patch 14 × merge 2) respeitando `lado_max` da torre Pixtral.

    @param altura altura original em pixels.
    @param largura largura original em pixels.
    @param fator múltiplo exigido nas duas dimensões (28).
    @param lado_max maior dimensão permitida (1540 = 55 × 28).
    @return tuple[int, int] (altura, largura) múltiplos de `fator`.
    @throws ErroImagem dimensão nula ou razão de aspecto acima de RAZAO_MAXIMA.
    @llmdoc Mantém a proporção da imagem quando algum lado supera `lado_max`, arredondando cada lado para múltiplo
            de 28 dentro de `[fator, lado_max]`.
    """
    if altura < 1 or largura < 1:
        raise ErroImagem("image has a zero dimension")
    if max(altura, largura) / min(altura, largura) > RAZAO_MAXIMA:
        raise ErroImagem("image aspect ratio is above %d (%dx%d)" % (RAZAO_MAXIMA, largura, altura))
    h, w = float(altura), float(largura)
    if h > lado_max or w > lado_max:
        escala = max(h / lado_max, w / lado_max)
        h = math.floor(h / escala)
        w = math.floor(w / escala)
    teto = (lado_max // fator) * fator
    altura_nova = min(teto, max(fator, int(math.ceil(h / fator)) * fator))
    largura_nova = min(teto, max(fator, int(math.ceil(w / fator)) * fator))
    return altura_nova, largura_nova


def preparar_rgb_pixtral(rgb: np.ndarray, altura_original: int, largura_original: int) -> ImagemPreparada:
    """Monta `ImagemPreparada` no formato Pixtral (`[H_p*W_p, 588]` BF16 com normalização CLIP e CRC-32).

    @param rgb matriz H×W×3 uint8, com H e W múltiplos de 28.
    @param altura_original altura original antes do redimensionamento.
    @param largura_original largura original antes do redimensionamento.
    @return ImagemPreparada com `formato="pixtral"`, `grade=(1, H/14, W/14)` e hash de conteúdo.
    @throws ErroImagem forma ou tipo fora do contrato Pixtral.
    """
    import numpy as np

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != CANAIS:
        raise ErroImagem("internal error: Pixtral RGB image must be HxWx3 uint8")
    altura, largura = rgb.shape[:2]
    if altura % PIXTRAL_FATOR or largura % PIXTRAL_FATOR:
        raise ErroImagem("internal error: resized Pixtral image is not a multiple of %d" % PIXTRAL_FATOR)
    grade = (1, altura // PIXTRAL_PATCH, largura // PIXTRAL_PATCH)
    rgb_cont = np.ascontiguousarray(rgb)
    provisoria = ImagemPreparada(rgb_cont, grade, b"", altura_original, largura_original, formato="pixtral")
    hash_b, bf16_b = _preparar_hash_e_bf16(provisoria)
    if bf16_b is not None:
        _armazenar_bf16_cache("pixtral", grade, hash_b, bf16_b)
    return ImagemPreparada(
        rgb_cont, grade, hash_b, altura_original, largura_original, formato="pixtral"
    )


def converter_para_pixtral(imagem: ImagemPreparada) -> ImagemPreparada:
    """Converte uma `ImagemPreparada` (inclusive só-cabeçalho) para o contrato da torre Pixtral 30L.

    @param imagem imagem preparada pelo tradutor (formato `"qwen"` ou já `"pixtral"`).
    @return ImagemPreparada no formato `"pixtral"` (múltiplo de 28, patches 14×14, normalização CLIP).
    @throws ErroImagem dimensões inválidas.
    @llmdoc Reamostra usando `reamostrar_bicubico` em NumPy puro (sem PyTorch) mantendo 100% compatibilidade com o
            caminho só-cabeçalho de `count_tokens`.
    """
    if imagem.formato == "pixtral":
        return imagem
    altura_nova, largura_nova = redimensionamento_pixtral(imagem.altura_original, imagem.largura_original)
    if imagem.rgb is None:
        grade = (1, altura_nova // PIXTRAL_PATCH, largura_nova // PIXTRAL_PATCH)
        return ImagemPreparada(None, grade, b"", imagem.altura_original, imagem.largura_original, formato="pixtral")
    rgb = imagem.rgb
    if rgb.shape[:2] != (altura_nova, largura_nova):
        rgb = reamostrar_bicubico(rgb, altura_nova, largura_nova)
    return preparar_rgb_pixtral(rgb, imagem.altura_original, imagem.largura_original)


def tokens_da_imagem(altura: int, largura: int, formato: str = "qwen") -> int:
    """Tokens visuais que uma imagem deste tamanho original ocupa no prompt.

    @param altura altura original em pixels.
    @param largura largura original em pixels.
    @param formato `"qwen"` (padrão, fator 32 via `redimensionamento_inteligente`) ou `"pixtral"` (fator 28 via
           `redimensionamento_pixtral`).
    @return int tokens de imagem pós-fusão 2×2, igual a `ImagemPreparada.tokens`.
    @throws ErroImagem dimensões inválidas ou formato desconhecido.
    @llmdoc Só depende do tamanho, que o cabeçalho do arquivo dá antes de decodificar: é a conta que
            `imagem_de_bytes` confere contra o orçamento do pedido antes do `load()`.
    """
    if formato == "pixtral":
        altura_nova, largura_nova = redimensionamento_pixtral(altura, largura)
        return (altura_nova // PIXTRAL_FATOR) * (largura_nova // PIXTRAL_FATOR)
    if formato != "qwen":
        raise ErroImagem("unsupported vision format %r" % formato)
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


def _conferir_cabecalho(imagem, formatos: list[str], reservar: Callable[[int], None] | None,
                        formato_visao: str = "qwen") -> tuple[int, int]:
    """Confere pelo cabeçalho formato, quadros, modo, área e tokens da imagem aberta, sem decodificar os pixels.

    @param imagem `PIL.Image.Image` aberta por `_abrir_imagem`.
    @param formatos formatos aceitos.
    @param reservar função chamada com os tokens da imagem (o orçamento do pedido, que levanta a recusa quando a soma
           passa do limite), ou None sem orçamento (prova e testes).
    @param formato_visao `"qwen"` (padrão) ou `"pixtral"`, usado na conta de `tokens_da_imagem`.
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
    tokens = tokens_da_imagem(altura, largura, formato=formato_visao)
    if reservar is not None:
        reservar(tokens)
    return altura, largura


def tamanho_pelo_cabecalho(dados: bytes, tipo_midia: str | None,
                           reservar: Callable[[int], None] | None,
                           formato_visao: str = "qwen") -> tuple[int, int]:
    """Tamanho original da imagem pelo cabeçalho, com todas as conferências de `_conferir_cabecalho`, sem decodificar.

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado (já conferido contra TIPOS_MIDIA), ou None.
    @param reservar orçamento de tokens do pedido, ou None.
    @param formato_visao `"qwen"` (padrão) ou `"pixtral"`.
    @return tuple[int, int] (altura, largura) originais.
    @throws ErroImagem os de `_abrir_imagem` e `_conferir_cabecalho`; o que `reservar` levantar.
    @llmdoc Caminho da contagem de tokens (`imagem_de_bytes` com `so_cabecalho`): o `count_tokens` recusa e conta como
            a geração, sem pagar a decodificação.
    """
    imagem, formatos = _abrir_imagem(dados, tipo_midia)
    with imagem:
        return _conferir_cabecalho(imagem, formatos, reservar, formato_visao=formato_visao)


def _decodificar_rgb(dados: bytes, tipo_midia: str | None,
                     reservar: Callable[[int], None] | None,
                     formato_visao: str = "qwen") -> np.ndarray:
    """Abre a imagem só com o decodificador do formato aceito, confere o cabeçalho e devolve o RGB de 8 bits.

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado (já conferido contra TIPOS_MIDIA), ou None.
    @param reservar função chamada com os tokens da imagem antes de decodificar os pixels (o orçamento do pedido,
           que levanta a recusa quando a soma passa do limite), ou None sem orçamento (prova e testes).
    @param formato_visao `"qwen"` (padrão) ou `"pixtral"`.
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
        _conferir_cabecalho(imagem, formatos, reservar, formato_visao=formato_visao)
        try:
            imagem.load()
            convertida = imagem if imagem.mode == "RGB" else imagem.convert("RGB")
            return np.array(convertida, dtype=np.uint8)
        except MemoryError:
            raise
        except Exception as erro:
            raise ErroImagem("could not decode the image: %s: %s" % (type(erro).__name__, erro)) from erro


_CACHE_VISAO_TTL_S = 300.0
"""Prazo de retenção (5 min) de imagens e payloads BF16 nos caches LRU em memória."""

_CACHE_VISAO_MAX_ITENS = 16
"""Limite de imagens preparadas mantidas no cache LRU em memória."""

_CACHE_VISAO_MAX_BYTES = 128 * 1024 * 1024
"""Teto de memória (128 MiB de RGB) do cache LRU de imagens preparadas."""

_CACHE_BF16_MAX_ITENS = 16
"""Limite de payloads BF16 mantidos no cache LRU em memória."""

_CACHE_BF16_MAX_BYTES = 128 * 1024 * 1024
"""Teto total (128 MiB) do cache LRU de payloads BF16."""

_CACHE_BF16_MAX_ITEM_BYTES = 64 * 1024 * 1024
"""Teto por imagem (64 MiB) para reter BF16 no cache (imagens maiores seguem sob demanda)."""

_CACHE_VISAO_TRAVA = threading.Lock()
_CACHE_VISAO: OrderedDict[tuple[str, str | None, int, bytes], tuple[ImagemPreparada, int, float]] = OrderedDict()
_CACHE_VISAO_BYTES = 0
_CACHE_BF16: OrderedDict[tuple[str, tuple[int, int, int], bytes], tuple[bytes, int, float]] = OrderedDict()
_CACHE_BF16_BYTES = 0
_CACHE_VISAO_TIMER: threading.Timer | None = None


def _reagendar_expiracao_sob_trava(agora: float) -> None:
    """Agenda um único `threading.Timer` daemon para o vencimento mais próximo nos caches (sob `_CACHE_VISAO_TRAVA`).

    @param agora instante monotônico atual (`time.monotonic()`).
    @return None
    @llmdoc Mantém zero timers ativos quando ambos os caches estão vazios; garante que imagens e BF16 sejam liberados
            da RAM após `_CACHE_VISAO_TTL_S` mesmo sem nenhuma nova requisição de imagem.
    """
    global _CACHE_VISAO_TIMER
    proximo_ts: float | None = None
    if _CACHE_VISAO:
        proximo_ts = next(iter(_CACHE_VISAO.values()))[2]
    if _CACHE_BF16:
        ts_b = next(iter(_CACHE_BF16.values()))[2]
        proximo_ts = ts_b if proximo_ts is None else min(proximo_ts, ts_b)
    if proximo_ts is None:
        if _CACHE_VISAO_TIMER is not None:
            _CACHE_VISAO_TIMER.cancel()
            _CACHE_VISAO_TIMER = None
        return
    if _CACHE_VISAO_TIMER is not None:
        return
    atraso = max(0.05, (proximo_ts + _CACHE_VISAO_TTL_S) - agora + 0.05)
    timer = threading.Timer(atraso, _varrer_expirados_timer)
    timer.daemon = True
    _CACHE_VISAO_TIMER = timer
    timer.start()


def _varrer_expirados_timer() -> None:
    """Callback do timer daemon: remove entradas vencidas e reagenda somente se restar algum item vivo.

    @return None
    @llmdoc Executado em thread daemon leve; não retém recursos quando os caches esvaziam.
    """
    global _CACHE_VISAO_TIMER
    agora = time.monotonic()
    with _CACHE_VISAO_TRAVA:
        _CACHE_VISAO_TIMER = None
        _expirar_caches_sob_trava(agora)
        _reagendar_expiracao_sob_trava(agora)


def _expirar_caches_sob_trava(agora: float) -> None:
    """Remove entradas vencidas (TTL > `_CACHE_VISAO_TTL_S`) dos dois caches LRU (chamada sob `_CACHE_VISAO_TRAVA`).

    @param agora instante monotônico atual (`time.monotonic()`).
    @return None
    @llmdoc Como `OrderedDict` mantém acesso mais recente no fim, os itens mais antigos ficam no início.
    """
    global _CACHE_VISAO_BYTES, _CACHE_BF16_BYTES
    limite = agora - _CACHE_VISAO_TTL_S
    while _CACHE_VISAO:
        chave, (_im, nbytes, ts) = next(iter(_CACHE_VISAO.items()))
        if ts >= limite:
            break
        _CACHE_VISAO.pop(chave)
        _CACHE_VISAO_BYTES -= nbytes
    while _CACHE_BF16:
        chave_b, (_bf, nbytes_b, ts_b) = next(iter(_CACHE_BF16.items()))
        if ts_b >= limite:
            break
        _CACHE_BF16.pop(chave_b)
        _CACHE_BF16_BYTES -= nbytes_b


def _armazenar_bf16_cache(formato: str, grade: tuple[int, int, int], hash_b: bytes, dados_bf16: bytes) -> None:
    """Armazena o payload BF16 no cache LRU+TTL limitado `_CACHE_BF16`.

    @param formato `"qwen"` ou `"pixtral"`.
    @param grade `(t, h, w)` da imagem.
    @param hash_b hash de conteúdo de 8 bytes.
    @param dados_bf16 bytes BF16 little-endian.
    @return None
    @llmdoc Não retém item acima de `_CACHE_BF16_MAX_ITEM_BYTES`; despeja os mais antigos se passar do teto.
    """
    custo = len(dados_bf16)
    if custo == 0 or custo > _CACHE_BF16_MAX_ITEM_BYTES or custo > _CACHE_BF16_MAX_BYTES:
        return
    agora = time.monotonic()
    chave = (formato, grade, hash_b)
    global _CACHE_BF16_BYTES
    with _CACHE_VISAO_TRAVA:
        _expirar_caches_sob_trava(agora)
        anterior = _CACHE_BF16.pop(chave, None)
        if anterior is not None:
            _CACHE_BF16_BYTES -= anterior[1]
        _CACHE_BF16[chave] = (dados_bf16, custo, agora)
        _CACHE_BF16_BYTES += custo
        while len(_CACHE_BF16) > _CACHE_BF16_MAX_ITENS or _CACHE_BF16_BYTES > _CACHE_BF16_MAX_BYTES:
            if len(_CACHE_BF16) <= 1:
                break
            _, (_, rem_bytes, _) = _CACHE_BF16.popitem(last=False)
            _CACHE_BF16_BYTES -= rem_bytes
        _reagendar_expiracao_sob_trava(agora)


def _buscar_bf16_cache(formato: str, grade: tuple[int, int, int], hash_b: bytes) -> bytes | None:
    """Busca o payload BF16 no cache LRU+TTL `_CACHE_BF16`.

    @param formato `"qwen"` ou `"pixtral"`.
    @param grade `(t, h, w)` da imagem.
    @param hash_b hash de conteúdo de 8 bytes.
    @return bytes | None payload BF16 em cache se vivo dentro do TTL, ou None.
    @llmdoc Atualiza LRU e timestamp no hit.
    """
    agora = time.monotonic()
    chave = (formato, grade, hash_b)
    with _CACHE_VISAO_TRAVA:
        _expirar_caches_sob_trava(agora)
        item = _CACHE_BF16.get(chave)
        if item is None:
            return None
        dados_bf16, custo, _ts = item
        _CACHE_BF16[chave] = (dados_bf16, custo, agora)
        _CACHE_BF16.move_to_end(chave)
        return dados_bf16


def _bytes_imagem_cache(imagem: ImagemPreparada) -> int:
    """Estima os bytes RGB ocupados por uma `ImagemPreparada` no cache LRU.

    @param imagem imagem preparada.
    @return int total em bytes do array RGB.
    @llmdoc Usado para controlar o orçamento de memória `_CACHE_VISAO_MAX_BYTES`.
    """
    return int(imagem.rgb.nbytes) if imagem.rgb is not None else 0


def limpar_cache_imagens() -> None:
    """Limpa os caches LRU de imagens preparadas e de payloads BF16, cancelando o timer de expiração.

    @return None
    @llmdoc Chamado na liberação da troca (ociosidade, troca de modelo ou `MotorReal.desligar`) e em testes para
            liberar RAM unificada e evitar retenção de imagens de clientes após encerrar ou pausar o serviço.
    """
    global _CACHE_VISAO_BYTES, _CACHE_BF16_BYTES, _CACHE_VISAO_TIMER
    with _CACHE_VISAO_TRAVA:
        if _CACHE_VISAO_TIMER is not None:
            _CACHE_VISAO_TIMER.cancel()
            _CACHE_VISAO_TIMER = None
        _CACHE_VISAO.clear()
        _CACHE_VISAO_BYTES = 0
        _CACHE_BF16.clear()
        _CACHE_BF16_BYTES = 0


def imagem_de_bytes(dados: bytes, tipo_midia: str | None, reservar: Callable[[int], None] | None,
                    so_cabecalho: bool = False, formato: str = "qwen") -> ImagemPreparada:
    """Decodifica, converte em RGB, redimensiona e prepara uma imagem (ou só lê o tamanho, para a contagem).

    @param dados bytes do arquivo de imagem.
    @param tipo_midia tipo MIME declarado pelo cliente (`image/png`...), ou None quando o cliente não declara.
    @param reservar orçamento de tokens de imagem do pedido (`OrcamentoImagens.reservar` do motor), chamado antes de
           decodificar os pixels; None só na prova e nos testes, sem motor.
    @param so_cabecalho verdadeiro na contagem de tokens (`OrcamentoImagens.so_contagem`): devolve a imagem só de
           cabeçalho, com a grade do tamanho redimensionado, `rgb` None e hash vazio, sem decodificar os pixels.
    @param formato `"qwen"` (padrão, fator 32 / `redimensionamento_inteligente`) ou `"pixtral"` (fator 28 /
           `redimensionamento_pixtral`, redimensionando diretamente do original em uma única reamostragem).
    @return ImagemPreparada pronta para o prompt (ou só para contar os tokens dele).
    @throws ErroImagem tipo declarado fora de TIPOS_MIDIA, formato desconhecido e os de `_decodificar_rgb`; o que
            `reservar` levantar (PedidoInvalido do motor); ImportError sem Pillow ou sem numpy.
    @llmdoc Sem orientação EXIF, `convert("RGB")` e reamostragem bicúbica em NumPy puro (`reamostrar_bicubico`). No
            formato `"pixtral"`, redimensiona diretamente do RGB original para múltiplo de 28 sem passar pelo
            redimensionamento Qwen (evita dupla reamostragem e garante contagem de orçamento coerente). Mantém um
            cache LRU+TTL limitado (`_CACHE_VISAO`, 5 min / 16 itens / 128 MiB) indexado por
            `(formato, tipo_midia, len, blake2b)` para evitar refazer decode + bicúbico quando o cliente reenvia a
            mesma imagem em turnos sucessivos; mesmo no hit, confere `Image.MAX_IMAGE_PIXELS` e executa `reservar`.
    """
    if tipo_midia is not None and tipo_midia not in TIPOS_MIDIA:
        raise ErroImagem("unsupported media type %r; use %s" % (tipo_midia, ", ".join(TIPOS_MIDIA)))
    if formato not in ("qwen", "pixtral"):
        raise ErroImagem("unsupported vision format %r" % formato)
    if so_cabecalho:
        altura, largura = tamanho_pelo_cabecalho(dados, tipo_midia, reservar, formato_visao=formato)
        if formato == "pixtral":
            altura_nova, largura_nova = redimensionamento_pixtral(altura, largura)
            grade = (1, altura_nova // PIXTRAL_PATCH, largura_nova // PIXTRAL_PATCH)
            return ImagemPreparada(None, grade, b"", altura, largura, formato="pixtral")
        altura_nova, largura_nova = redimensionamento_inteligente(altura, largura)
        grade = (1, altura_nova // TAMANHO_PATCH, largura_nova // TAMANHO_PATCH)
        return ImagemPreparada(None, grade, b"", altura, largura)
    chave_cache = (formato, tipo_midia, len(dados), hashlib.blake2b(dados, digest_size=16).digest())
    agora = time.monotonic()
    with _CACHE_VISAO_TRAVA:
        _expirar_caches_sob_trava(agora)
        item_cache = _CACHE_VISAO.get(chave_cache)
        if item_cache is not None:
            imagem_cache, custo_item, _ts = item_cache
            _CACHE_VISAO[chave_cache] = (imagem_cache, custo_item, agora)
            _CACHE_VISAO.move_to_end(chave_cache)
        else:
            imagem_cache = None
    if imagem_cache is not None:
        from PIL import Image
        if (Image.MAX_IMAGE_PIXELS is not None
                and imagem_cache.largura_original * imagem_cache.altura_original > Image.MAX_IMAGE_PIXELS):
            raise ErroImagem(
                "image of %dx%d pixels is above the decoder limit of %d pixels; send a smaller image"
                % (imagem_cache.largura_original, imagem_cache.altura_original, Image.MAX_IMAGE_PIXELS)
            )
        if reservar is not None:
            reservar(imagem_cache.tokens)
        return imagem_cache
    rgb = _decodificar_rgb(dados, tipo_midia, reservar, formato_visao=formato)
    altura, largura = rgb.shape[:2]
    if formato == "pixtral":
        altura_nova, largura_nova = redimensionamento_pixtral(altura, largura)
        if (altura_nova, largura_nova) != (altura, largura):
            rgb = reamostrar_bicubico(rgb, altura_nova, largura_nova)
        preparada = preparar_rgb_pixtral(rgb, altura, largura)
    else:
        altura_nova, largura_nova = redimensionamento_inteligente(altura, largura)
        if (altura_nova, largura_nova) != (altura, largura):
            rgb = reamostrar_bicubico(rgb, altura_nova, largura_nova)
        preparada = preparar_rgb(rgb, altura, largura)
    custo_bytes = _bytes_imagem_cache(preparada)
    if custo_bytes <= _CACHE_VISAO_MAX_BYTES:
        if preparada.rgb is not None:
            preparada.rgb.flags.writeable = False
        agora_ins = time.monotonic()
        global _CACHE_VISAO_BYTES
        with _CACHE_VISAO_TRAVA:
            _expirar_caches_sob_trava(agora_ins)
            anterior = _CACHE_VISAO.pop(chave_cache, None)
            if anterior is not None:
                _CACHE_VISAO_BYTES -= anterior[1]
            _CACHE_VISAO[chave_cache] = (preparada, custo_bytes, agora_ins)
            _CACHE_VISAO_BYTES += custo_bytes
            while len(_CACHE_VISAO) > _CACHE_VISAO_MAX_ITENS or _CACHE_VISAO_BYTES > _CACHE_VISAO_MAX_BYTES:
                if len(_CACHE_VISAO) <= 1:
                    break
                _, (_, removido_bytes, _) = _CACHE_VISAO.popitem(last=False)
                _CACHE_VISAO_BYTES -= removido_bytes
            _reagendar_expiracao_sob_trava(agora_ins)
    return preparada


def _pesos_bicubico_aten_u8(in_size: int, out_size: int):
    """Calcula índices e pesos inteiros em ponto fixo idênticos ao `_compute_weights_aa_u8` do ATen (PyTorch).

    @param in_size dimensão de entrada (> 0).
    @param out_size dimensão de saída (> 0).
    @return tuple[np.ndarray, np.ndarray, int] `(xmins, pesos_i32, precisao_bits)`.
    @llmdoc Usa filtro bicúbico de Keys (`a = -0,5`) com suporte `2 * max(scale, 1)`, normalização em `float64` e
            quantização em `int16` (`precisao` inicial 22 bits reduzida até `round(max|w| * 2^prec) < 32768`).
    """
    import numpy as np

    scale = float(in_size) / float(out_size)
    support = 2.0 * scale if scale >= 1.0 else 2.0
    max_k = int(math.ceil(support)) * 2 + 1
    invscale = 1.0 / scale if scale >= 1.0 else 1.0

    centros = scale * (np.arange(out_size, dtype=np.float64) + 0.5)
    xmins = np.maximum(np.floor(centros - support + 0.5).astype(np.int64), 0)
    xmaxs = np.minimum(np.floor(centros + support + 0.5).astype(np.int64), in_size)
    xsizes = xmaxs - xmins

    j = np.arange(max_k, dtype=np.int64)[None, :]
    valido = j < xsizes[:, None]
    x = np.abs((j + xmins[:, None] - centros[:, None] + 0.5) * invscale)

    w = np.zeros_like(x)
    m1 = valido & (x < 1.0)
    m2 = valido & (x >= 1.0) & (x < 2.0)
    x1 = x[m1]
    x2 = x[m2]
    w[m1] = ((1.5 * x1 - 2.5) * x1) * x1 + 1.0
    w[m2] = ((-0.5 * x2 + 2.5) * x2 - 4.0) * x2 + 2.0

    somas = w.sum(axis=1, keepdims=True)
    np.divide(w, somas, out=w, where=somas != 0.0)

    max_w = float(np.max(np.abs(w))) if w.size else 0.0
    prec = 22
    while prec > 0:
        if int(round(max_w * (1 << prec))) < (1 << 15):
            break
        prec -= 1
    escala = float(1 << prec)
    pesos_i = np.where(w >= 0.0, np.floor(0.5 + w * escala), np.ceil(-0.5 + w * escala)).astype(np.int32)
    return xmins, pesos_i, prec


def reamostrar_bicubico(rgb: np.ndarray, altura: int, largura: int) -> np.ndarray:
    """Reamostragem bicúbica com antialias sobre uint8 em NumPy puro, bit a bit igual ao ATen (`torchvision`).

    @param rgb matriz H×W×3 uint8.
    @param altura altura de saída.
    @param largura largura de saída.
    @return np.ndarray matriz altura×largura×3 uint8 contígua.
    @throws ImportError sem o pacote `numpy`.
    @llmdoc Reproduz bit a bit (`max_diff == 0`) o `torch.nn.functional.interpolate(mode="bicubic",
            align_corners=False, antialias=True)` sobre `uint8` em duas passagens separáveis (horizontal e vertical)
            com pesos quantizados em ponto fixo (`_pesos_bicubico_aten_u8`), processando em faixas para manter pico
            de RAM limitado (~8 MiB por faixa) sem exigir `torch` no ambiente.
    """
    import numpy as np

    h_in, w_in, c = rgb.shape
    if h_in == altura and w_in == largura:
        return np.ascontiguousarray(rgb)

    if w_in != largura:
        xmins, pesos, prec = _pesos_bicubico_aten_u8(w_in, largura)
        init = np.int32(1 << (prec - 1))
        max_k = pesos.shape[1]
        tmp = np.empty((h_in, largura, c), dtype=np.uint8)
        idx = np.clip(xmins[:, None] + np.arange(max_k, dtype=np.int64)[None, :], 0, w_in - 1)
        pesos_i32 = pesos[:, :, None]
        faixa = max(1, min(64, (8 * 1024 * 1024) // max(1, largura * max_k * c * 4)))
        for r0 in range(0, h_in, faixa):
            r1 = min(h_in, r0 + faixa)
            bloco = rgb[r0:r1].astype(np.int32)
            soma = (bloco[:, idx, :] * pesos_i32[None, :, :, :]).sum(axis=2, dtype=np.int32) + init
            tmp[r0:r1] = np.clip(soma >> prec, 0, 255).astype(np.uint8)
    else:
        tmp = rgb

    if h_in != altura:
        xmins, pesos, prec = _pesos_bicubico_aten_u8(h_in, altura)
        init = np.int32(1 << (prec - 1))
        max_k = pesos.shape[1]
        out = np.empty((altura, largura, c), dtype=np.uint8)
        idx = np.clip(xmins[:, None] + np.arange(max_k, dtype=np.int64)[None, :], 0, h_in - 1)
        pesos_i32 = pesos[:, :, None, None]
        faixa = max(1, min(64, (8 * 1024 * 1024) // max(1, largura * max_k * c * 4)))
        for r0 in range(0, altura, faixa):
            r1 = min(altura, r0 + faixa)
            amostras = tmp[idx[r0:r1], :, :].astype(np.int32)
            soma = (amostras * pesos_i32[r0:r1]).sum(axis=1, dtype=np.int32) + init
            out[r0:r1] = np.clip(soma >> prec, 0, 255).astype(np.uint8)
    else:
        out = tmp
    return np.ascontiguousarray(out)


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
                     so_cabecalho: bool = False, formato: str = "qwen") -> ImagemPreparada:
    """Imagem preparada a partir do base64 de um bloco Anthropic ou de uma URL `data:` da OpenAI.

    @param texto dados em base64.
    @param tipo_midia tipo MIME declarado (obrigatório na Anthropic e na URL `data:`), ou None.
    @param reservar orçamento de tokens de imagem do pedido (ver `imagem_de_bytes`).
    @param so_cabecalho só o tamanho, para a contagem de tokens (ver `imagem_de_bytes`).
    @param formato `"qwen"` (padrão) ou `"pixtral"`.
    @return ImagemPreparada
    @throws ErroImagem os de `bytes_de_base64` e de `imagem_de_bytes`; o que `reservar` levantar.
    @llmdoc Ponto de entrada dos tradutores.
    """
    return imagem_de_bytes(bytes_de_base64(texto), tipo_midia, reservar, so_cabecalho, formato=formato)


_RE_URL_DADOS = re.compile(r"data:(?P<tipo>[^;,]+)(?P<parametros>(;[^;,]*)*);base64,(?P<dados>.*)", re.DOTALL)


def imagem_de_url_dados(url: str, reservar: Callable[[int], None] | None,
                        so_cabecalho: bool = False, formato: str = "qwen") -> ImagemPreparada:
    """Imagem preparada a partir de uma URL `data:<tipo>;base64,<dados>`.

    @param url URL `data:`.
    @param reservar orçamento de tokens de imagem do pedido (ver `imagem_de_bytes`).
    @param so_cabecalho só o tamanho, para a contagem de tokens (ver `imagem_de_bytes`).
    @param formato `"qwen"` (padrão) ou `"pixtral"`.
    @return ImagemPreparada
    @throws ErroImagem URL `data:` sem `;base64,` ou com tipo fora de TIPOS_MIDIA, e os de `imagem_de_base64`; o que
            `reservar` levantar.
    @llmdoc Parâmetros extras entre o tipo e `;base64` (por exemplo `;charset=...`) são aceitos e ignorados.
    """
    casamento = _RE_URL_DADOS.fullmatch(url)
    if casamento is None:
        raise ErroImagem("data URL must have the form data:<media type>;base64,<data>")
    return imagem_de_base64(casamento.group("dados"), casamento.group("tipo").strip().lower(), reservar,
                            so_cabecalho, formato=formato)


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
            raise ValueError("checkpoint tokenizer without the token %s" % token)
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
        raise FileNotFoundError("tokenizer.json missing: %s" % caminho)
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

    @llmdoc `inicio` é o índice, nos IDs do prompt, do primeiro token de imagem (`<|image_pad|>` no Qwen ou `[IMG]`
            no Pixtral); no Qwen ocupa `imagem.tokens` posições, no Pixtral ocupa `comprimento = h_m * (w_m + 1)`
            posições incluindo `[IMG_BREAK]` e `[IMG_END]`. `rope` é a posição M-RoPE do eixo temporal (0 no Pixtral).
    """

    imagem: ImagemPreparada
    inicio: int
    rope: int = 0
    comprimento: int | None = None

    @property
    def fim(self) -> int:
        """Índice depois do último token da imagem no prompt.

        @return int inicio + comprimento (ou inicio + imagem.tokens quando comprimento é None).
        @llmdoc Limite exclusivo do trecho da imagem no prompt.
        """
        return self.inicio + (self.comprimento if self.comprimento is not None else self.imagem.tokens)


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
            raise ValueError("prompt images out of order or overlapping")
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
            raise ValueError("identity key with an element outside the contract at position %d: %r" % (posicao, valor))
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
                    raise ValueError("image item without ImagemPreparada")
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
