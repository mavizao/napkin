"""Conversor de ajustes finos (fine-tunes) do Qwen4-35B-A3B em BF16 para o formato do motor NAPKIN, sem PyTorch.

Responsabilidades:
- Comparar o ajuste com o modelo base da Qwen só pelos JSONs e cabeçalhos safetensors, antes de baixar pesos: mesma
  arquitetura, mesmos tensores, mesmas formas e BF16;
- Planejar a saída com o modelo base como molde: os mesmos arquivos do base, na mesma ordem, porque o motor exige um
  número fixo de shards e cada ajuste é repartido de um jeito;
- Separar os experts que a Qwen guarda juntos por camada: os do alvo viram MXFP4 (peso + escala, um par por expert) e os
  do MTP ficam em BF16, um tensor por expert, como no checkpoint da AMD;
- Buscar no modelo base o MTP ou a torre de visão que o ajuste não traz;
- Gravar `config.json`, `generation_config.json` e o tokenizador que o servidor lê.

@package napkin.converters.conversor_ajuste_qwen4
@llmdoc Chamado por `napkin convert`. A leitura HTTP, a quantização, a gravação dos shards e a retomada são as de
        `conversor_qwen4.py`; aqui ficam só o plano e os arquivos pequenos. Mensagens para o usuário em inglês;
        identificadores e documentação em português.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import threading
import urllib.parse
from pathlib import Path

from .conversor_qwen4 import (
    GIB,
    NOME_ESCALA_NGRAM,
    PREFIXO_MTP,
    PREFIXO_VISUAL,
    RE_COMPARTILHADO,
    RE_NGRAM,
    Fonte,
    Plano,
    ShardSaida,
    TensorFonte,
    TensorSaida,
    converter,
    ler_cabecalho,
)
from .recibo_qwen4 import registrar_ajuste

VERSAO_CONVERSOR_AJUSTE = "qwen4-35b-a3b-ajuste/v1"
"""Identidade da receita de conversão de um ajuste."""

SHARDS_MOTOR = 33
"""Arquivos `.safetensors` que o motor exige na pasta (`SHARDS_CHECKPOINT` em `kernels/host_win/leiaute_pesos.h`)."""

PREFIXO_ARQUIVO_BASE = "base:"
"""Prefixo de `TensorFonte.arquivo` para um tensor lido do modelo base."""

RE_EXPERTS_JUNTOS = re.compile(r"^((?:model\.language_model|mtp)\.layers\.\d+\.mlp\.experts\.)(gate_up_proj|down_proj)$")
"""Tensor BF16 com os experts de uma camada juntos: `[E, 2·ffn, oculto]` (gate e depois up) ou `[E, oculto, ffn]`."""

GRUPOS_DO_BASE = {PREFIXO_MTP: "MTP weights", PREFIXO_VISUAL: "vision tower"}
"""Partes que podem vir do modelo base quando faltam inteiras no ajuste."""

RECEITA_QUARK = {
    "quant_method": "quark",
    "global_quant_config": {"weight": {
        "dtype": "fp4", "qscheme": "per_group", "group_size": 32, "scale_format": "e8m0",
        "scale_calculation_mode": "even", "round_method": "half_even", "is_dynamic": False,
    }},
    "export": {"weight_format": "real_quantized", "pack_method": "reorder"},
}
"""`quantization_config` gravado no `config.json`: a receita da AMD, que `quantizacao_mx.py` reproduz."""

CHAVES_LIVRES_CONFIG = frozenset({
    "attention_dropout", "bos_token_id", "dtype", "eos_token_id", "initializer_range", "mamba_ssm_dtype",
    "max_position_embeddings", "mtp", "output_router_logits", "pad_token_id", "router_aux_loss_coef", "torch_dtype",
    "transformers_version", "use_cache",
})
"""Chaves do `text_config` que podem diferir do modelo base: não mudam a conta que o motor faz."""

NOMES_ATENCAO = {"indexed_attention": "full_attention"}
"""Nomes novos do Transformers em `layer_types` -> nome que o modelo base e o motor usam."""

ARQUIVOS_COPIADOS = ("LICENSE", "README.md", "preprocessor_config.json", "processor_config.json",
                     "video_preprocessor_config.json")
"""Arquivos do ajuste copiados como estão, quando existem."""


class FonteComBase:
    """Leitura de um ajuste e do modelo base dele com o mesmo contrato de `Fonte`."""

    ler_em_blocos = Fonte.ler_em_blocos

    def __init__(self, ajuste: Fonte, base: Fonte) -> None:
        """Guarda as duas fontes.

        @param ajuste Fonte do repositório do ajuste.
        @param base Fonte do repositório do modelo base.
        @return None
        @llmdoc `repositorio`, `revisao` e `raiz` são os do ajuste, e vão para o recibo e o estado de retomada.
        """
        self.ajuste, self.base = ajuste, base
        self.repositorio, self.revisao, self.raiz = ajuste.repositorio, ajuste.revisao, ajuste.raiz
        self.conexoes = ajuste.conexoes

    @property
    def bytes_lidos(self) -> int:
        """Bytes lidos das duas fontes.

        @return int Soma.
        @llmdoc Usado no recibo e no resumo final.
        """
        return self.ajuste.bytes_lidos + self.base.bytes_lidos

    def ler(self, relativo: str, inicio: int, tamanho: int, *, cancelar: threading.Event | None = None) -> bytes:
        """Lê uma faixa do ajuste, ou do modelo base quando o arquivo tem `PREFIXO_ARQUIVO_BASE`.

        @param relativo Arquivo, com ou sem o prefixo.
        @param inicio Deslocamento inicial em bytes.
        @param tamanho Quantidade exata de bytes.
        @param cancelar Evento opcional de cancelamento cooperativo.
        @return bytes Dados lidos.
        @throws RuntimeError Os de `Fonte.ler`.
        @llmdoc Dois-pontos não aparece nos nomes de shard do Hugging Face, então o prefixo não colide.
        """
        if relativo.startswith(PREFIXO_ARQUIVO_BASE):
            return self.base.ler(relativo.removeprefix(PREFIXO_ARQUIVO_BASE), inicio, tamanho, cancelar=cancelar)
        return self.ajuste.ler(relativo, inicio, tamanho, cancelar=cancelar)


def resolver_revisao(repositorio: str, revisao: str) -> str:
    """Traduz um branch, uma tag ou um commit do Hugging Face no commit completo.

    @param repositorio Repositório (`<dono>/<nome>`).
    @param revisao Branch, tag ou commit.
    @return str Commit de 40 dígitos hexadecimais.
    @throws urllib.error.HTTPError Repositório ou revisão inexistente, ou sem acesso.
    @throws RuntimeError Resposta sem commit.
    @llmdoc A conversão fixa o commit no começo: um push no meio dela não mistura duas versões dos pesos.
    """
    consulta = Fonte(repositorio, "0" * 40)
    url = f"https://huggingface.co/api/models/{repositorio}/revision/{urllib.parse.quote(revisao, safe='')}"
    _, _, dados = consulta._abrir(url)
    commit = json.loads(dados).get("sha")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"Hugging Face returned no commit for {repositorio} at {revisao}")
    return commit


def conferir_config_ajuste(config: dict, config_base: dict) -> None:
    """Confere que o `config.json` do ajuste descreve a mesma rede do modelo base.

    @param config `config.json` do ajuste.
    @param config_base `config.json` do modelo base.
    @return None
    @throws ValueError Outra arquitetura, pesos já quantizados ou valor que muda a conta do motor.
    @llmdoc Só compara chaves presentes nos dois: o Transformers novo muda chaves de lugar e acrescenta outras. As
            formas dos tensores, conferidas em `planejar_ajuste`, cobrem as dimensões de qualquer jeito.
    """
    if config.get("model_type") != config_base["model_type"]:
        raise ValueError(f"the architecture is {config.get('model_type')!r}, and only fine-tunes of Qwen4-35B-A3B "
                         f"({config_base['model_type']!r}) can be converted")
    if config.get("quantization_config"):
        metodo = config["quantization_config"].get("quant_method")
        raise ValueError(f"the weights are already quantized ({metodo}): use the original BF16 repository")
    texto, texto_base = config.get("text_config") or {}, config_base["text_config"]
    for chave in sorted((set(texto) & set(texto_base)) - CHAVES_LIVRES_CONFIG):
        valor, esperado = texto[chave], texto_base[chave]
        if chave == "layer_types":
            valor = [NOMES_ATENCAO.get(tipo, tipo) for tipo in valor]
        elif isinstance(valor, dict) and isinstance(esperado, dict):
            comuns = set(valor) & set(esperado)
            valor, esperado = {k: valor[k] for k in comuns}, {k: esperado[k] for k in comuns}
        if valor != esperado:
            raise ValueError(f"text_config.{chave} is {valor!r}, and the engine is built for {esperado!r}")


def _ler_tensores(fonte: Fonte, indice: dict) -> dict[str, TensorFonte]:
    """Lê os cabeçalhos de todos os shards do índice.

    @param fonte Fonte de leitura.
    @param indice `model.safetensors.index.json`.
    @return dict[str, TensorFonte] Tensores por nome.
    @throws ValueError Índice que não bate com os cabeçalhos.
    @llmdoc Só alguns KiB por shard.
    """
    mapa = indice["weight_map"]
    arquivos = sorted(set(mapa.values()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=fonte.conexoes) as leitor:
        cabecalhos = list(leitor.map(lambda arquivo: ler_cabecalho(fonte, arquivo)[1], arquivos))
    tensores = {t.nome: t for lista in cabecalhos for t in lista if mapa.get(t.nome) == t.arquivo}
    fora = [t.nome for lista in cabecalhos for t in lista if t.nome not in mapa]
    if set(tensores) != set(mapa) or fora:
        raise ValueError(f"the index of {fonte.repositorio} does not match its safetensors files (e.g. "
                         f"{(sorted(set(mapa) - set(tensores)) + fora)[0]})")
    return tensores


def _casar_com_base(ajuste: dict[str, TensorFonte], base: dict[str, TensorFonte]) -> tuple[dict[str, TensorFonte], list[str]]:
    """Escolhe de onde vem cada tensor do modelo base.

    @param ajuste Tensores do ajuste.
    @param base Tensores do modelo base.
    @return tuple[dict[str, TensorFonte], list[str]] Origem de cada nome do base e os rótulos das partes tiradas do base.
    @throws ValueError Tensor que sobra, falta ou tem outra forma ou dtype.
    @llmdoc Uma parte de `GRUPOS_DO_BASE` só vem do base quando falta inteira: uma parte pela metade é um upload
            incompleto, e misturar as duas versões daria pesos que ninguém treinou.
    """
    sobram = sorted(set(ajuste) - set(base))
    if sobram:
        raise ValueError(f"{len(sobram)} tensors are not part of Qwen4-35B-A3B (first: {sobram[0]})")
    origem = dict(ajuste)
    do_base = []
    for prefixo, rotulo in GRUPOS_DO_BASE.items():
        if not any(nome.startswith(prefixo) for nome in ajuste):
            do_base.append(rotulo)
            origem.update({nome: TensorFonte(t.nome, t.dtype, t.forma, PREFIXO_ARQUIVO_BASE + t.arquivo, t.inicio, t.bytes)
                           for nome, t in base.items() if nome.startswith(prefixo)})
    faltam = sorted(set(base) - set(origem))
    if faltam:
        raise ValueError(f"{len(faltam)} tensors are missing (first: {faltam[0]})")
    for nome, esperado in base.items():
        t = origem[nome]
        if (t.dtype, t.forma) != (esperado.dtype, esperado.forma):
            raise ValueError(f"{nome} is {t.dtype} {list(t.forma)}, expected {esperado.dtype} {list(esperado.forma)}")
    return origem, do_base


def separar_experts(t: TensorFonte) -> list[TensorFonte]:
    """Divide um tensor de experts juntos em um tensor por matriz, sem ler os dados.

    @param t Tensor `...experts.gate_up_proj` ou `...experts.down_proj`.
    @return list[TensorFonte] Faixas do mesmo arquivo, em ordem e contíguas, com os nomes que o motor espera.
    @throws ValueError Nome ou forma fora do esperado.
    @llmdoc Ordem de `gate_up_proj`: gate do expert 0, up do expert 0, gate do expert 1...
    """
    casado = RE_EXPERTS_JUNTOS.match(t.nome)
    if casado is None or len(t.forma) != 3:
        raise ValueError(f"not a tensor with the experts of a layer: {t.nome} {list(t.forma)}")
    matrizes = ("gate", "up") if casado.group(2) == "gate_up_proj" else ("down",)
    experts, linhas_juntas, colunas = t.forma
    if linhas_juntas % len(matrizes):
        raise ValueError(f"{t.nome} has an odd number of rows: {list(t.forma)}")
    linhas = linhas_juntas // len(matrizes)
    tamanho = t.bytes // (experts * len(matrizes))
    return [
        TensorFonte(f"{casado.group(1)}{expert}.{matriz}_proj.weight", t.dtype, (linhas, colunas), t.arquivo,
                    t.inicio + (expert * len(matrizes) + posicao) * tamanho, tamanho)
        for expert in range(experts) for posicao, matriz in enumerate(matrizes)
    ]


def _par_mxfp4(t: TensorFonte, transformacao: str) -> list[TensorSaida]:
    """Peso e escala MXFP4 de uma matriz BF16.

    @param t Matriz BF16 `[linhas, colunas]`.
    @param transformacao Prefixo da transformação (`mxfp4` ou `expert`).
    @return list[TensorSaida] Peso `[linhas, colunas/2]` e escala `[linhas, colunas/32]`.
    @throws ValueError Matriz fora de BF16 2D com colunas múltiplas de 32.
    @llmdoc `expert` é a transformação que `escrever_shard` lê em blocos de várias matrizes.
    """
    if t.dtype != "BF16" or len(t.forma) != 2 or t.forma[1] % 32:
        raise ValueError(f"{t.nome} cannot be quantized to MXFP4: {t.dtype} {list(t.forma)}")
    linhas, colunas = t.forma
    return [TensorSaida(t.nome, "U8", (linhas, colunas // 2), f"{transformacao}_peso", t),
            TensorSaida(t.nome + "_scale", "U8", (linhas, colunas // 32), f"{transformacao}_escala", t)]


def planejar_ajuste(fonte: FonteComBase) -> tuple[Plano, list[str], list[str]]:
    """Monta e valida o plano de conversão de um ajuste, só com JSONs e cabeçalhos.

    @param fonte Ajuste e modelo base.
    @return tuple[Plano, list[str], list[str]] Plano, partes tiradas do modelo base e arquivos safetensors do ajuste
            fora do índice (não usados).
    @throws ValueError Repositório sem safetensors, ou ajuste que o motor não roda.
    @llmdoc `Plano.config` é o do modelo base com `RECEITA_QUARK`: `conferir_config_ajuste` já garantiu que a rede é a
            mesma, e o motor lê nomes de chaves que o Transformers novo muda.
    """
    ajuste, base = fonte.ajuste, fonte.base
    arquivos = ajuste.listar()
    for exigido in ("config.json", "model.safetensors.index.json"):
        if exigido not in arquivos:
            raise ValueError(f"{ajuste.repositorio} has no {exigido}: the converter needs the BF16 safetensors "
                             "repository, not GGUF files or a LoRA adapter")
    config_base = json.loads(base.ler_arquivo("config.json"))
    conferir_config_ajuste(json.loads(ajuste.ler_arquivo("config.json")), config_base)
    indice = json.loads(ajuste.ler_arquivo("model.safetensors.index.json"))
    indice_base = json.loads(base.ler_arquivo("model.safetensors.index.json"))
    tensores_base = _ler_tensores(base, indice_base)
    origem, do_base = _casar_com_base(_ler_tensores(ajuste, indice), tensores_base)
    por_arquivo: dict[str, list[TensorSaida]] = {}
    partes: dict[int, TensorFonte] = {}
    visuais: list[TensorFonte] = []
    for molde in sorted(tensores_base.values(), key=lambda t: (t.arquivo, t.inicio)):
        t = origem[molde.nome]
        if t.nome.startswith(PREFIXO_VISUAL):
            visuais.append(t)
            continue
        saida = por_arquivo.setdefault(molde.arquivo, [])
        ngram = RE_NGRAM.match(t.nome)
        if ngram:
            partes[int(ngram.group(1))] = t
            saida.append(TensorSaida(t.nome, "F8_E4M3", t.forma, "fp8_ngram", t))
            if int(ngram.group(1)) == 0:
                saida.append(TensorSaida(NOME_ESCALA_NGRAM, "BF16", (1,), "escala_ngram", None))
        elif RE_EXPERTS_JUNTOS.match(t.nome):
            for matriz in separar_experts(t):
                if t.nome.startswith(PREFIXO_MTP):
                    saida.append(TensorSaida(matriz.nome, matriz.dtype, matriz.forma, "copia", matriz))
                else:
                    saida.extend(_par_mxfp4(matriz, "expert"))
        elif RE_COMPARTILHADO.match(t.nome):
            saida.extend(_par_mxfp4(t, "mxfp4"))
        else:
            saida.append(TensorSaida(t.nome, t.dtype, t.forma, "copia", t))
    if len(por_arquivo) != SHARDS_MOTOR:
        raise ValueError(f"the plan has {len(por_arquivo)} weight files, and the engine expects {SHARDS_MOTOR}")
    if sorted(partes) != list(range(config_base["text_config"]["split_ngram_parts"])):
        raise ValueError("the parts of the n-gram table are not contiguous")
    shards = [ShardSaida(arquivo, {"format": "pt"}, saida, False) for arquivo, saida in por_arquivo.items()]
    fora_do_indice = sorted(set(a for a in arquivos if a.endswith(".safetensors")) - set(indice["weight_map"].values()))
    plano = Plano({**config_base, "quantization_config": RECEITA_QUARK}, indice_base, shards,
                  [partes[n] for n in sorted(partes)], arquivos, visuais)
    return plano, do_base, fora_do_indice


def _escolher_tokenizador(fonte: FonteComBase, arquivos: list[str]) -> tuple[bytes, dict]:
    """Lê o tokenizador do ajuste no formato `tokenizers`, ou o do modelo base quando ele não traz um.

    @param fonte Ajuste e modelo base.
    @param arquivos Arquivos do ajuste.
    @return tuple[bytes, dict] `tokenizer.json` e `tokenizer_config.json` com `chat_template`.
    @throws ValueError Nenhum chat template encontrado.
    @llmdoc Ordem: `tokenizer.json` na raiz (o que o Transformers grava), `tokenizer-compat/` (o da Qwen) e o do modelo
            base. O template sai do `chat_template.jinja` ao lado do tokenizador, do da raiz, do próprio
            `tokenizer_config.json` ou, por último, do modelo base.
    """
    pasta_compat = "tokenizer-compat/"
    if "tokenizer.json" in arquivos and "tokenizer_config.json" in arquivos:
        leitor, pasta = fonte.ajuste, ""
    elif {pasta_compat + "tokenizer.json", pasta_compat + "tokenizer_config.json"} <= set(arquivos):
        leitor, pasta = fonte.ajuste, pasta_compat
    else:
        print(f"{fonte.repositorio} has no tokenizer.json: using the tokenizer of {fonte.base.repositorio}", flush=True)
        leitor, pasta = fonte.base, pasta_compat
    configuracao = json.loads(leitor.ler_arquivo(pasta + "tokenizer_config.json"))
    template = next((fonte.ajuste.ler_arquivo(nome).decode("utf-8")
                     for nome in dict.fromkeys((pasta + "chat_template.jinja", "chat_template.jinja"))
                     if nome in arquivos), configuracao.get("chat_template"))
    if not isinstance(template, str) or not template:
        print(f"{fonte.repositorio} has no chat template: using the one of {fonte.base.repositorio}", flush=True)
        template = fonte.base.ler_arquivo(pasta_compat + "chat_template.jinja").decode("utf-8")
    if not template:
        raise ValueError("no chat template found")
    configuracao["chat_template"] = template
    return leitor.ler_arquivo(pasta + "tokenizer.json"), configuracao


def copiar_pequenos_ajuste(fonte: FonteComBase, plano: Plano, pasta: Path) -> dict[str, int]:
    """Grava `config.json`, `generation_config.json`, o tokenizador e os arquivos de `ARQUIVOS_COPIADOS`.

    @param fonte Ajuste e modelo base.
    @param plano Plano validado (`arquivos_pequenos` é a lista de arquivos do ajuste).
    @param pasta Pasta de saída.
    @return dict[str, int] Arquivo -> bytes gravados.
    @throws ValueError Sem chat template.
    @llmdoc Repositórios de ajuste trazem scripts, imagens e benchmarks: só entra o que o motor e o servidor leem, mais
            a licença e o README. Sem `eos_token_id` no `generation_config.json`, vale o do modelo base, porque o
            servidor para por ele.
    """
    arquivos = plano.arquivos_pequenos
    tokenizador, configuracao = _escolher_tokenizador(fonte, arquivos)
    geracao = fonte.ajuste.ler_arquivo("generation_config.json") if "generation_config.json" in arquivos else b"{}"
    if json.loads(geracao).get("eos_token_id") is None:
        geracao = fonte.base.ler_arquivo("generation_config.json")
    conteudos = {
        "config.json": (json.dumps(plano.config, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "generation_config.json": geracao,
        "tokenizer.json": tokenizador,
        "tokenizer_config.json": (json.dumps(configuracao, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    }
    conteudos.update({nome: fonte.ajuste.ler_arquivo(nome) for nome in ARQUIVOS_COPIADOS if nome in arquivos})
    for nome, conteudo in conteudos.items():
        (pasta / nome).write_bytes(conteudo)
    return {nome: len(conteudo) for nome, conteudo in conteudos.items()}


def converter_ajuste(fonte: FonteComBase, plano: Plano, do_base: list[str], pasta: Path, *,
                     pasta_visao: Path | None = None, piso_livre: int = 6 * GIB, bloco: int = 64 * 1024**2) -> dict:
    """Baixa e converte um ajuste já planejado, com retomada por shard.

    @param fonte Ajuste e modelo base.
    @param plano Plano de `planejar_ajuste`.
    @param do_base Partes tiradas do modelo base (vão para o recibo).
    @param pasta Pasta de saída.
    @param pasta_visao Pasta onde gravar `torre_visao.safetensors`, ou None para não gravar.
    @param piso_livre Bytes livres mínimos exigidos no volume.
    @param bloco Bytes por leitura HTTP.
    @return dict Recibo gravado em `conversao-qwen4.json`.
    @throws RuntimeError Estado de outra conversão na pasta, espaço insuficiente ou falha de leitura.
    @throws ValueError Valor não finito nos pesos.
    @llmdoc A identidade da retomada leva a revisão do modelo base, porque o plano sai dele. `registrar_ajuste` vem por
            último: sem ele no recibo, a conversão não terminou.
    """
    versao = f"{VERSAO_CONVERSOR_AJUSTE}+{fonte.base.repositorio}@{fonte.base.revisao}"
    recibo = converter(fonte, Path(pasta), piso_livre=piso_livre, bloco=bloco, pasta_visao=pasta_visao, versao=versao,
                       planejador=lambda _: plano, copiador=copiar_pequenos_ajuste)
    registrar_ajuste(Path(pasta), repositorio=fonte.repositorio, revisao=fonte.revisao,
                     base=fonte.base.repositorio, revisao_base=fonte.base.revisao, partes_do_base=do_base)
    return recibo
