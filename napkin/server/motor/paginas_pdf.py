"""PDF com páginas escaneadas: cada página vira uma imagem do pedido.

Responsabilidades:
- Escolher o tamanho de cada página pelos tokens de imagem que ainda cabem no pedido e reservá-los antes de converter.
- Converter as páginas no processo de `conversor_pdf.py` e prepará-las no formato do modelo servido.
- Montar o documento na ordem das páginas: o texto das que têm texto e a imagem das escaneadas.

@package napkin.server.motor
@llmdoc O servidor HTTP só entrega aqui o PDF que tem página escaneada (`llm_http_server.contract.Media`). O mesmo arquivo na mesma
        posição da conversa recebe sempre os mesmos tamanhos, então o prefixo guardado continua valendo entre os turnos.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from llm_http_server.contract import REFUSAL_MEDIA_EXCEEDED, InvalidRequest, Media, MediaBudget

from .visao import (FATOR_DIMENSAO, PIXTRAL_FATOR, PIXTRAL_MAX_LADO, PIXTRAL_PATCH, RAZAO_MAXIMA, TAMANHO_PATCH, ErroImagem,
                    ImagemPreparada, preparar_rgb, preparar_rgb_pixtral)

TOKENS_PAGINA_MAXIMO = 1400
"""Tokens de imagem de uma página quando sobra espaço: uma folha A4 fica com cerca de 1.200 pixels de altura."""
TOKENS_PAGINA_MINIMO = 500
"""Menor tamanho aceito: abaixo disso o texto de uma folha A4 deixa de ser legível."""
PRAZO_CONVERSOR_S = 60.0
"""Prazo de cada execução do conversor."""
AVISO_PAGINA_NAO_LIDA = "[Note: this page is scanned and was not read: the image limit of the request was reached.]"
"""Texto no lugar da página escaneada que não coube, num PDF que também tem páginas de texto."""
AVISO_PAGINA_COM_ERRO = "[Note: this page is scanned and was not read: it could not be converted to an image.]"
"""Texto no lugar da página escaneada que o PDFium não converteu, num PDF que também tem páginas de texto."""
AVISO_PAGINA_EM_FERRAMENTA = "[Note: this page is scanned and was not read: this model takes images only in user messages.]"
"""Texto no lugar da página escaneada de um PDF devolvido por ferramenta, no modelo que não aceita imagem ali."""


@dataclass(frozen=True)
class DocumentoPreparado:
    """Partes de um PDF na ordem das páginas.

    @llmdoc O `repr` traz os textos e o hash de cada imagem, então serve à chave do prompt preparado (`_chave_pedido`).
    """

    partes: tuple[str | ImagemPreparada, ...]


def _rodar_conversor(dados: bytes, pedidos: list[str]) -> bytes:
    """Executa `conversor_pdf.py` com o PDF na entrada padrão.

    @param dados bytes do PDF.
    @param pedidos argumentos do conversor.
    @return bytes saída padrão.
    @throws ErroImagem PDF que o PDFium não lê ou conversão acima do prazo.
    """
    comando = [sys.executable, "-I", str(Path(__file__).with_name("conversor_pdf.py")), *pedidos]
    try:
        saida = subprocess.run(comando, input=dados, capture_output=True, timeout=PRAZO_CONVERSOR_S)
    except subprocess.TimeoutExpired:
        raise ErroImagem("converting the PDF pages to images took more than %d seconds" % PRAZO_CONVERSOR_S) from None
    if saida.returncode:
        linhas = saida.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ErroImagem("could not convert the PDF pages to images: %s"
                         % (linhas[-1] if linhas else "the converter ended with code %d" % saida.returncode))
    return saida.stdout


def tamanho_da_pagina(largura_pt: float, altura_pt: float, tokens: int, formato: str) -> tuple[int, int]:
    """Maior tamanho em pixels de uma página que cabe nos tokens dados.

    @param largura_pt largura em pontos.
    @param altura_pt altura em pontos.
    @param tokens teto de tokens de imagem.
    @param formato `"qwen"` ou `"pixtral"`.
    @return tuple[int, int] (largura, altura), múltiplos do bloco de um token (32 ou 28 pixels).
    @throws ErroImagem página sem área ou com razão de aspecto acima de RAZAO_MAXIMA.
    """
    if min(largura_pt, altura_pt) <= 0 or max(largura_pt, altura_pt) / min(largura_pt, altura_pt) > RAZAO_MAXIMA:
        raise ErroImagem("PDF page of %gx%g points cannot be converted to an image" % (largura_pt, altura_pt))
    bloco = PIXTRAL_FATOR if formato == "pixtral" else FATOR_DIMENSAO
    colunas, linhas = math.sqrt(tokens * largura_pt / altura_pt), math.sqrt(tokens * altura_pt / largura_pt)
    if formato == "pixtral":
        reducao = min(1.0, PIXTRAL_MAX_LADO / bloco / max(colunas, linhas))
        colunas, linhas = colunas * reducao, linhas * reducao
    return max(1, int(colunas)) * bloco, max(1, int(linhas)) * bloco


def _imagem_da_pagina(rgb: bytes | None, largura: int, altura: int, formato: str) -> ImagemPreparada:
    """Imagem de uma página já no tamanho final.

    @param rgb pixels RGB de 8 bits, ou None na contagem de tokens.
    @param largura largura em pixels.
    @param altura altura em pixels.
    @param formato `"qwen"` ou `"pixtral"`.
    @return ImagemPreparada completa, ou só de cabeçalho sem os pixels.
    """
    if rgb is None:
        patch = PIXTRAL_PATCH if formato == "pixtral" else TAMANHO_PATCH
        return ImagemPreparada(None, (1, altura // patch, largura // patch), b"", altura, largura, formato=formato)
    import numpy as np

    preparar = preparar_rgb_pixtral if formato == "pixtral" else preparar_rgb
    return preparar(np.frombuffer(rgb, dtype=np.uint8).reshape(altura, largura, 3), altura, largura)


def _medir_paginas(dados: bytes) -> list[list[float]]:
    """Tamanho de cada página, pela contagem do PDFium.

    @param dados bytes do PDF.
    @return list[list[float]] `[largura, altura]` em pontos, na ordem das páginas.
    @throws ErroImagem PDF que o PDFium não lê.
    """
    return json.loads(_rodar_conversor(dados, []))


def _paginas_que_cabem(orcamento: MediaBudget) -> int:
    """Quantas páginas de TOKENS_PAGINA_MINIMO cabem nos tokens de imagem ainda livres no pedido.

    @param orcamento orçamento de mídia do pedido.
    @return int
    """
    return max(0, orcamento.capabilities.max_media_tokens - orcamento.tokens) // TOKENS_PAGINA_MINIMO


def _converter_paginas(dados: bytes, tamanhos: list[list[float]], numeros: tuple[int, ...], orcamento: MediaBudget,
                       formato: str) -> dict[int, ImagemPreparada]:
    """Converte páginas em imagens e reserva os tokens delas.

    @param dados bytes do PDF.
    @param tamanhos tamanhos de `_medir_paginas`.
    @param numeros páginas a converter, a partir de 1; não pode haver mais do que `_paginas_que_cabem`.
    @param orcamento orçamento de mídia do pedido.
    @param formato `"qwen"` ou `"pixtral"`.
    @return dict[int, ImagemPreparada] imagem de cada página, só de cabeçalho quando o pedido é uma contagem.
    @throws ErroImagem página que não pode ser convertida; nesse caso nada foi reservado.
    @llmdoc As páginas dividem por igual os tokens livres, até TOKENS_PAGINA_MAXIMO cada uma.
    """
    livres = orcamento.capabilities.max_media_tokens - orcamento.tokens
    teto = min(TOKENS_PAGINA_MAXIMO, livres // len(numeros))
    medidas = {numero: tamanho_da_pagina(*tamanhos[numero - 1], teto, formato) for numero in numeros}
    pixels = None if orcamento.count_only else _rodar_conversor(
        dados, ["%d:%d:%d" % (numero, *medida) for numero, medida in medidas.items()])
    bloco = PIXTRAL_FATOR if formato == "pixtral" else FATOR_DIMENSAO
    paginas, inicio = {}, 0
    for numero, (largura, altura) in medidas.items():
        orcamento.reserve((largura // bloco) * (altura // bloco))
        fim = inicio + largura * altura * 3
        paginas[numero] = _imagem_da_pagina(None if pixels is None else pixels[inicio:fim], largura, altura, formato)
        inicio = fim
    return paginas


def preparar_pdf(midia: Media, orcamento: MediaBudget, formato: str) -> DocumentoPreparado:
    """Converte as páginas escaneadas de um PDF e monta o documento.

    @param midia PDF entregue pelo servidor, com `page_texts` e `scanned_pages` quando também tem páginas de texto.
    @param orcamento orçamento de mídia do pedido, com `max_media_tokens` definido.
    @param formato `"qwen"` ou `"pixtral"`.
    @return DocumentoPreparado com as imagens só de cabeçalho quando o pedido é uma contagem.
    @throws InvalidRequest `media_exceeded` com mais páginas do que cabem num PDF só de páginas escaneadas; ErroImagem PDF só de
            páginas escaneadas que não pode ser convertido.
    @llmdoc Num PDF que também tem texto, a página escaneada que não cabe vira AVISO_PAGINA_NAO_LIDA, e a que o PDFium não converte
            vira AVISO_PAGINA_COM_ERRO: recusar o arquivo perderia o texto dele. O PDFium pode contar outro número de páginas que o
            servidor num arquivo malformado, e aí a posição das páginas não é confiável: conta como falha de conversão.
    """
    if not midia.page_texts:
        tamanhos = _medir_paginas(midia.data)
        numeros = tuple(range(1, len(tamanhos) + 1))
        limite, cabem = orcamento.capabilities.max_media_tokens, _paginas_que_cabem(orcamento)
        if len(numeros) > cabem:
            raise InvalidRequest(REFUSAL_MEDIA_EXCEEDED,
                                 "this PDF has %d scanned pages, and only %d fit in this request: a page takes at least %d image "
                                 "tokens, and %d of the %d of a request are free; send fewer pages"
                                 % (len(numeros), cabem, TOKENS_PAGINA_MINIMO, limite - orcamento.tokens, limite))
        paginas = _converter_paginas(midia.data, tamanhos, numeros, orcamento, formato)
        return DocumentoPreparado(tuple(paginas[numero] for numero in numeros))
    lidas, aviso = midia.scanned_pages[:_paginas_que_cabem(orcamento)], AVISO_PAGINA_NAO_LIDA
    paginas = {}
    if lidas:
        try:
            tamanhos = _medir_paginas(midia.data)
            if len(tamanhos) != len(midia.page_texts):
                raise ErroImagem("the PDF has %d or %d pages" % (len(midia.page_texts), len(tamanhos)))
            paginas = _converter_paginas(midia.data, tamanhos, lidas, orcamento, formato)
        except ErroImagem as erro:
            print("[NAPKIN] PDF read without its scanned pages: %s" % erro, file=sys.stderr, flush=True)
            aviso = AVISO_PAGINA_COM_ERRO
    partes: list[str | ImagemPreparada] = []
    for numero, texto in enumerate(midia.page_texts, start=1):
        if texto:
            partes.append(texto)
        if numero in midia.scanned_pages:
            partes.append(paginas.get(numero, aviso))
    return DocumentoPreparado(tuple(partes))
