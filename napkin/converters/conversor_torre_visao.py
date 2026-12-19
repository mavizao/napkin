"""Conversor da torre de visão: copia os tensores `model.visual.*` do checkpoint para um shard próprio.

Responsabilidades:
  - achar no `model.safetensors.index.json` do checkpoint todos os tensores com o prefixo `model.visual.` e o shard
    de cada um;
  - ler o cabeçalho safetensors desses shards e copiar os bytes de cada tensor, sem conversão (BF16 cru), para um
    `torre_visao.safetensors` novo, com os mesmos nomes, dtypes e formas, na ordem alfabética dos nomes;
  - gravar ao lado o recibo `torre_visao.json` (origem, quantidade de tensores e bytes, e a lista com nome, forma e
    shard de origem).

Uso: `python -I -m napkin.converters.conversor_torre_visao <pasta do checkpoint> <pasta de saída>`; por exemplo
`weights\\qwen3.8-flash-next kernels\\qwen3.8-flash-next\\vision`.

@package megakernel.modelo
@llmdoc O carregador do motor lê este shard por host_win/torre_visao.h (montar_plano_torre_visao), que exige os 333
  tensores do vision_config em BF16. Os pesos de texto não são tocados: o plano de texto (host_win/leiaute_pesos.h)
  segue descartando `model.visual.*` dos shards do checkpoint, e este shard fica fora da pasta do checkpoint. A cópia
  vai para um arquivo temporário na pasta de saída e só é renomeada no fim, então um shard pela metade nunca fica com
  o nome final. Falha com RuntimeError em índice sem tensor visual, dtype diferente de BF16, tamanho em bytes que não
  bate com a forma, cabeçalho malformado ou leitura curta.
"""

import json
import math
import os
import struct
import sys
from pathlib import Path

PREFIXO_VISUAL = "model.visual."
PEDACO_COPIA = 64 << 20


def ler_cabecalho(caminho):
    """Lê o cabeçalho de um shard safetensors.

    @param caminho: Path do shard
    @return: (dicionário do cabeçalho sem `__metadata__`, deslocamento do início dos dados)
    @raises RuntimeError: cabeçalho ausente ou malformado
    """
    with open(caminho, "rb") as arquivo:
        bruto = arquivo.read(8)
        if len(bruto) != 8:
            raise RuntimeError(f"shard sem cabeçalho: {caminho}")
        tamanho = struct.unpack("<Q", bruto)[0]
        texto = arquivo.read(tamanho)
        if len(texto) != tamanho:
            raise RuntimeError(f"cabeçalho truncado: {caminho}")
    cabecalho = json.loads(texto)
    cabecalho.pop("__metadata__", None)
    return cabecalho, 8 + tamanho


def planejar(pasta):
    """Lista os tensores visuais do checkpoint com shard, dtype, forma e posição dos bytes.

    @param pasta: Path da pasta do checkpoint
    @return: lista de dicionários {nome, shard, dtype, forma, inicio, bytes}, em ordem alfabética do nome
    @raises RuntimeError: índice sem tensor visual, tensor ausente do shard indicado, dtype diferente de BF16,
        data_offsets com fim antes do início ou bytes diferentes de prod(forma)·2
    """
    indice =json.loads((pasta / "model.safetensors.index.json").read_text())["weight_map"]
    visuais = sorted(nome for nome in indice if nome.startswith(PREFIXO_VISUAL))
    if not visuais:
        raise RuntimeError(f"nenhum tensor {PREFIXO_VISUAL}* no índice de {pasta}")
    cabecalhos = {}
    plano = []
    for nome in visuais:
        shard = indice[nome]
        if shard not in cabecalhos:
            cabecalhos[shard] = ler_cabecalho(pasta / shard)
        cabecalho, base = cabecalhos[shard]
        if nome not in cabecalho:
            raise RuntimeError(f"{nome} indicado em {shard} mas ausente do cabeçalho")
        entrada = cabecalho[nome]
        if entrada["dtype"] != "BF16":
            raise RuntimeError(f"{nome} com dtype {entrada['dtype']}, esperava BF16")
        inicio, fim = entrada["data_offsets"]
        if fim < inicio:
            raise RuntimeError(f"{nome} com data_offsets invertidos: fim {fim} antes do início {inicio}")
        esperado = 2 * math.prod(entrada["shape"])
        if fim - inicio != esperado:
            raise RuntimeError(f"{nome} com {fim - inicio} bytes, a forma BF16 {entrada['shape']} pede {esperado}")
        plano.append({"nome": nome, "shard": shard, "dtype": entrada["dtype"], "forma": entrada["shape"],
                      "inicio": base + inicio, "bytes": fim - inicio})
    return plano


def gravar(pasta, saida, plano):
    """Grava o shard da torre e o recibo.

    @param pasta: Path da pasta do checkpoint
    @param saida: Path da pasta de saída (criada se não existir)
    @param plano: lista devolvida por planejar
    @return: dicionário do recibo gravado
    @raises RuntimeError: leitura curta de algum shard de origem
    """
    saida.mkdir(parents=True, exist_ok=True)
    cabecalho = {"__metadata__": {"format": "pt", "origem": str(pasta)}}
    deslocamento = 0
    for tensor in plano:
        cabecalho[tensor["nome"]] = {"dtype": tensor["dtype"], "shape": tensor["forma"],
                                     "data_offsets": [deslocamento, deslocamento + tensor["bytes"]]}
        deslocamento += tensor["bytes"]
    texto = json.dumps(cabecalho, separators=(",", ":")).encode()
    texto += b" " * ((8 - len(texto) % 8) % 8)
    destino = saida / "torre_visao.safetensors"
    temporario = saida / "torre_visao.safetensors.parcial"
    with open(temporario, "wb") as arquivo:
        arquivo.write(struct.pack("<Q", len(texto)))
        arquivo.write(texto)
        abertos = {}
        try:
            for tensor in plano:
                origem = abertos.get(tensor["shard"])
                if origem is None:
                    origem = abertos[tensor["shard"]] = open(pasta / tensor["shard"], "rb")
                origem.seek(tensor["inicio"])
                restante = tensor["bytes"]
                while restante:
                    pedaco = origem.read(min(restante, PEDACO_COPIA))
                    if not pedaco:
                        raise RuntimeError(f"leitura curta em {tensor['nome']} ({tensor['shard']})")
                    arquivo.write(pedaco)
                    restante -= len(pedaco)
        finally:
            for origem in abertos.values():
                origem.close()
        arquivo.flush()
        os.fsync(arquivo.fileno())
    os.replace(temporario, destino)
    recibo = {
        "origem": str(pasta),
        "shard": str(destino),
        "tensores": len(plano),
        "bytes_tensores": deslocamento,
        "bytes_arquivo": destino.stat().st_size,
        "lista": [{"nome": t["nome"], "forma": t["forma"], "dtype": t["dtype"], "shard_origem": t["shard"]} for t in plano],
    }
    (saida / "torre_visao.json").write_text(json.dumps(recibo, indent=1, ensure_ascii=False) + "\n")
    return recibo


def principal(argumentos):
    """Ponto de entrada.

    @param argumentos: [pasta do checkpoint, pasta de saída]
    @return: 0 em sucesso
    @raises RuntimeError: uso inválido ou falha de leitura
    """
    if len(argumentos) != 2:
        raise RuntimeError("usage: conversor_torre_visao.py <checkpoint folder> <output folder>")
    pasta, saida = Path(argumentos[0]), Path(argumentos[1])
    plano = planejar(pasta)
    recibo = gravar(pasta, saida, plano)
    print(f"Vision tower: {recibo['tensores']} tensors, {recibo['bytes_tensores']} bytes in {recibo['shard']}")
    return 0


if __name__ == "__main__":
    sys.exit(principal(sys.argv[1:]))
