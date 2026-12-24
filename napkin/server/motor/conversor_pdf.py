"""Processo à parte que mede e converte páginas de um PDF com o PDFium.

Responsabilidades:
- Sem argumento, ler o PDF da entrada padrão e escrever em JSON a largura e a altura de cada página, em pontos.
- Com `<página>:<largura>:<altura>` por argumento, escrever as páginas pedidas em RGB de 8 bits, nos tamanhos pedidos, uma depois
  da outra.

@package napkin.server.motor
@llmdoc Executado pelo caminho, por `paginas_pdf.py`, e não importa nada do pacote. Fica fora do processo do servidor porque o PDFium é
        código nativo, que não aceita duas threads ao mesmo tempo e pode cair com um arquivo malformado. Erro sai em uma linha no
        stderr, com código 1.
"""
import json
import sys

import pypdfium2
from PIL import Image


def principal(pedidos: list[str]) -> None:
    """Mede as páginas ou converte as pedidas.

    @param pedidos `<página>:<largura>:<altura>` de cada página, com a primeira página em 1; vazio só mede.
    @return None
    @throws pypdfium2.PdfiumError PDF que não abre ou página que não pode ser lida.
    @llmdoc `init_forms` faz os campos preenchidos de um formulário aparecerem na imagem.
    """
    documento = pypdfium2.PdfDocument(sys.stdin.buffer.read())
    if not pedidos:
        sys.stdout.write(json.dumps([documento.get_page_size(i) for i in range(len(documento))]))
        return
    documento.init_forms()
    for pedido in pedidos:
        numero, largura, altura = map(int, pedido.split(":"))
        pagina = documento[numero - 1]
        largura_pt, altura_pt = pagina.get_size()
        imagem = pagina.render(scale=max(largura / largura_pt, altura / altura_pt)).to_pil().convert("RGB")
        sys.stdout.buffer.write(imagem.resize((largura, altura), Image.Resampling.BICUBIC).tobytes())


if __name__ == "__main__":
    try:
        principal(sys.argv[1:])
    except Exception as erro:
        sys.exit(f"{type(erro).__name__}: {erro}")
