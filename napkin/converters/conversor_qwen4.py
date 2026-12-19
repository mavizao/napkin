"""Conversor streaming de `amd/Qwen4-35B-A3B-Quark-MXFP4` para o formato do motor NAPKIN, sem PyTorch.

Responsabilidades:
- Ler o checkpoint Quark da AMD por HTTP Range (shard a shard, sem guardar o cru) ou de uma pasta local, validando
  `config.json`, `model.safetensors.index.json` e todos os cabeçalhos safetensors antes de escrever;
- Gerar a pasta de pesos pronta para o motor NAPKIN (`weights/qwen4-35b-a3b`):
  - copiar byte a byte todos os tensores já no formato do motor (experts roteados MXFP4, camadas não-expert BF16,
    MTP inteiro, `embed_tokens`, `lm_head`);
  - quantizar o expert compartilhado das 40 camadas (`mlp.shared_expert.{gate,up,down}_proj`) de BF16 para MXFP4
    (`U8` peso + `U8` `weight_scale`, receita Quark 0.13, `E8M0 <= 240`) usando apenas NumPy;
  - quantizar as 128 partes da tabela n-gram (PLE) de BF16 para FP8 OCP E4M3FN via LUT de 64 KiB (`uint16 -> uint8`),
    com `weight_scale` BF16 única calculada do `amax` global (primeira passada) e gravada no shard da `shard_0`; a
    primeira passada guarda cada parte BF16 num cache local (`PASTA_CACHE_NGRAM`), que a segunda passada lê no lugar
    da rede e apaga shard a shard, para a tabela (~38 GiB) ser baixada uma vez só;
  - manter os pesos de texto sem a torre visual (`model.visual.*`), com extração streaming opcional dos 333 tensores
    `model.visual.*` em BF16 cru para `torre_visao.safetensors` + `torre_visao.json` (seja durante `convert` com
    `--vision-output`, seja de forma independente no subcomando `vision` sem rebaixar os pesos de texto);
  - copiar `config.json`, tokenizador e arquivos pequenos, promovendo `tokenizer-compat/` para a raiz e injetando
    `chat_template.jinja` em `tokenizer_config.json`;
- Gravar estado de retomada atômico (`conversao-qwen4.estado.json`), recibo (`conversao-qwen4.json`) e o índice novo
  (`model.safetensors.index.json`), com checagem de disco livre antes de começar (pico simulado com o cache) e antes de
  cada shard, e barra de progresso dentro de cada parte n-gram e de cada shard;
- Conferir uma pasta convertida contra o plano e amostras da fonte (`conferir`), gerar cabeçalhos-somente para
  validação em CPU (`escrever_cabecalhos`) e extrair a torre de visão em streaming (`extrair_torre_visao`).

@package napkin.conversor_qwen4
@llmdoc Roda em Python 3.12 + NumPy puro (zero PyTorch). Integrado a `napkin pull qwen4-35b-a3b` e também executável
        como CLI própria (`python conversor_qwen4.py convert|verify|headers|vision`). Mensagens para o usuário em inglês;
        identificadores e documentação em português.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

try:
    from .quantizacao_mx import (
        bf16_para_f32,
        bf16_tem_nao_finito,
        construir_lut_fp8_bf16,
        escala_fp8_por_tensor_u16,
        quantizar_fp8_por_tensor_bf16,
        quantizar_mxfp4_bf16,
    )
except ImportError:
    from quantizacao_mx import (
        bf16_para_f32,
        bf16_tem_nao_finito,
        construir_lut_fp8_bf16,
        escala_fp8_por_tensor_u16,
        quantizar_fp8_por_tensor_bf16,
        quantizar_mxfp4_bf16,
    )

REPOSITORIO_AMD = "amd/Qwen4-35B-A3B-Quark-MXFP4"
"""Repositório de origem no Hugging Face."""

REVISAO_AMD = "3a6923b99623cdad0d42ad68935a7fbc7d85cce5"
"""Commit validado do repositório Quark da AMD."""

FONTE_PADRAO = f"https://huggingface.co/{REPOSITORIO_AMD}/resolve/{REVISAO_AMD}"
"""Raiz HTTP padrão da fonte."""

VERSAO_CONVERSOR = "qwen4-35b-a3b/v1"
"""Identidade da receita de conversão (idêntica byte a byte à da F4)."""

RE_NGRAM = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
"""Partes BF16 da tabela n-gram na fonte."""

NOME_ESCALA_NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
"""Escala BF16 única da tabela FP8 (nome esperado pelo carregador Engram do motor)."""

RE_COMPARTILHADO = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$")
"""Expert compartilhado BF16 das camadas do alvo (o do MTP permanece BF16)."""

E8M0_MAXIMO_KERNEL = 240
"""Maior código E8M0 admitido pelos kernels MXFP4 do motor."""

TAMANHO_DTYPE = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1,
}
"""Bytes por elemento dos dtypes safetensors aceitos."""

LIMITE_CABECALHO = 64 * 1024**2
"""Maior cabeçalho safetensors aceito."""

ARQUIVOS_TOKENIZADOR_COMPAT = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json",
                               "merges.txt")
"""Arquivos de `tokenizer-compat/` copiados também para a raiz da pasta de pesos."""

PREFIXO_VISUAL = "model.visual."
"""Prefixo da torre visual no checkpoint (omitida dos shards de texto e extraível para `torre_visao.safetensors`)."""

NOME_SHARD_VISAO = "torre_visao.safetensors"
"""Nome do shard próprio da torre de visão esperado por `kernels/host_win/torre_visao.h`."""

NOME_RECIBO_VISAO = "torre_visao.json"
"""Recibo JSON gravado ao lado de `torre_visao.safetensors`."""

DIMENSOES_TORRE_VISAO_FIXAS: dict[str, int] = {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "depth": 27,
    "in_channels": 3,
    "temporal_patch_size": 2,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "num_position_embeddings": 2304,
    "num_heads": 16,
}
"""Constantes fixas de `vision_config` exigidas pelos kernels compilados (`dimensoes_torre_visao.h`)."""

TENSORES_TORRE_VISAO_ESPERADOS = 3 + 12 * DIMENSOES_TORRE_VISAO_FIXAS["depth"] + 6
"""Quantidade canônica de tensores BF16 em `torre_visao.safetensors` (333)."""

NOME_RECIBO = "conversao-qwen4.json"
NOME_ESTADO = "conversao-qwen4.estado.json"
NOME_TRAVA = "conversao-qwen4.lock"
SHARDS_EM_PARALELO = 8
"""Shards convertidos ao mesmo tempo na segunda passada."""
CONEXOES_PADRAO = 8
"""Teto padrão de requisições HTTP em voo na fonte inteira."""
PASTA_CACHE_NGRAM = "ngram-cache"
"""Pasta, dentro da saída, com as partes BF16 da tabela n-gram baixadas na primeira passada (apagada no fim)."""
GIB = 1024**3


class _ErroRespostaHTTP(RuntimeError):
    """Falha transitória de resposta HTTP (status inesperado, Content-Range inválido ou corpo fora do limite).

    @llmdoc Tratada no laço de retentativas de `Fonte._abrir` sem ler corpos ilimitados para a RAM.
    """


class _RedirecionadorSemAuth(urllib.request.HTTPRedirectHandler):
    """Redirecionador HTTP que remove `Authorization` quando o host/esquema/porta de destino muda.

    @llmdoc Impede que `HF_TOKEN` seja vazado para CDNs externos (S3/Xet com URL pré-assinada) nos 302 de
            `huggingface.co/resolve/...` e evita HTTP 400 por conflito de autenticação dupla no CDN.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Cria a requisição redirecionada removendo `Authorization` em redirecionamento cross-origin.

        @param req Requisição original.
        @param fp Corpo da resposta 3xx.
        @param code Código HTTP 3xx.
        @param msg Razão HTTP.
        @param headers Cabeçalhos da resposta.
        @param newurl URL de destino.
        @return urllib.request.Request | None Nova requisição sem `Authorization` quando muda de origem.
        @llmdoc Compara `(scheme, hostname, port)` em minúsculas.
        """
        nova = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nova is None:
            return None
        orig = urlsplit(req.full_url)
        dest = urlsplit(nova.full_url)
        origem_id = (orig.scheme.lower(), (orig.hostname or "").lower(), orig.port)
        destino_id = (dest.scheme.lower(), (dest.hostname or "").lower(), dest.port)
        if origem_id != destino_id:
            for mapa_cab in (nova.headers, nova.unredirected_hdrs):
                for chave in [k for k in mapa_cab if k.lower() == "authorization"]:
                    del mapa_cab[chave]
        return nova


@contextmanager
def _trava_pasta(pasta: Path):
    """Toma trava exclusiva não bloqueante na pasta de destino durante conversão ou escrita de cabeçalhos.

    @param pasta Diretório de destino (criado se ainda não existir).
    @return Iterator[None] Contexto com a trava ativa.
    @throws RuntimeError Se outro processo já estiver gravando na mesma pasta.
    @llmdoc Usa `msvcrt.locking` no Windows e `fcntl.flock` no POSIX sobre `conversao-qwen4.lock`.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_trava = pasta / NOME_TRAVA
    arquivo = open(caminho_trava, "a+b")
    travado = False
    try:
        if os.name == "nt":
            import msvcrt
            arquivo.seek(0)
            if arquivo.read(1) == b"":
                arquivo.write(b"\0")
                arquivo.flush()
            arquivo.seek(0)
            try:
                msvcrt.locking(arquivo.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as erro:
                raise RuntimeError(
                    f"another conversion is already running in {pasta} (lock held on {caminho_trava})"
                ) from erro
            travado = True
        else:
            import fcntl
            try:
                fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as erro:
                raise RuntimeError(
                    f"another conversion is already running in {pasta} (lock held on {caminho_trava})"
                ) from erro
            travado = True
        yield
    finally:
        if travado:
            try:
                if os.name == "nt":
                    import msvcrt
                    arquivo.seek(0)
                    msvcrt.locking(arquivo.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(arquivo.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        arquivo.close()


@dataclass(frozen=True)
class TensorFonte:
    """Tensor de um shard da fonte: nome, dtype, forma e faixa absoluta de bytes no arquivo."""

    nome: str
    dtype: str
    forma: tuple[int, ...]
    arquivo: str
    inicio: int
    bytes: int


@dataclass
class TensorSaida:
    """Tensor a gravar: forma final, transformação e tensor de origem (None só na escala da tabela)."""

    nome: str
    dtype: str
    forma: tuple[int, ...]
    transformacao: str
    origem: TensorFonte | None

    @property
    def bytes(self) -> int:
        """Total de bytes do tensor gravado.

        @return int Produto da forma pelo tamanho do dtype.
        @llmdoc Usado no cálculo do cabeçalho safetensors e do espaço em disco.
        """
        return math.prod(self.forma) * TAMANHO_DTYPE[self.dtype]


@dataclass
class ShardSaida:
    """Shard a gravar: nome, metadados de origem, lista de tensores e flag de cópia integral."""

    arquivo: str
    metadados: dict | None
    tensores: list[TensorSaida]
    intacto: bool
    bytes_fonte: int = 0

    @property
    def bytes_dados(self) -> int:
        """Soma dos bytes dos tensores do shard (sem cabeçalho).

        @return int Total em bytes.
        @llmdoc Base para checagem de espaço livre e `metadata.total_size`.
        """
        return sum(t.bytes for t in self.tensores)


@dataclass
class Plano:
    """Plano completo de conversão validado a partir de config, índice e cabeçalhos."""

    config: dict
    indice: dict
    shards: list[ShardSaida]
    partes_ngram: list[TensorFonte]
    arquivos_pequenos: list[str]
    fatia_linhas: int | None = None
    descartados: list[TensorFonte] = field(default_factory=list)


class Fonte:
    """Leitura por faixa de bytes de uma raiz HTTP do Hugging Face ou de uma pasta local."""

    def __init__(self, raiz: str | Path, *, tentativas: int = 8, tempo_limite: int = 120,
                 conexoes: int = CONEXOES_PADRAO) -> None:
        """Inicializa a fonte HTTP Range ou local.

        @param raiz `https://huggingface.co/<repo>/resolve/<commit 40 hex>` ou caminho de pasta local.
        @param tentativas Tentativas por requisição transitória antes de falhar.
        @param tempo_limite Timeout em segundos por requisição HTTP.
        @param conexoes Teto de requisições HTTP em voo na fonte inteira (somando todos os shards em paralelo).
        @return None
        @throws ValueError Raiz HTTP fora do padrão, pasta inexistente ou `conexoes < 1`.
        @llmdoc Envia `Authorization: Bearer <HF_TOKEN>` quando `HF_TOKEN` ou `HUGGING_FACE_HUB_TOKEN` existir. O teto
                é um semáforo global em `ler`: vários shards lidos ao mesmo tempo dividem as mesmas `conexoes`.
        """
        self.raiz = str(raiz).rstrip("/")
        self.http = self.raiz.startswith("https://")
        if conexoes < 1:
            raise ValueError("connections must be at least 1")
        self.tentativas = tentativas
        self.tempo_limite = tempo_limite
        self.conexoes = conexoes
        self.bytes_lidos = 0
        self._trava = threading.Lock()
        self._vagas_http = threading.BoundedSemaphore(conexoes)
        self._token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        self._abridor = urllib.request.build_opener(_RedirecionadorSemAuth())
        if self.http:
            casado = re.match(r"^https://huggingface\.co/(.+)/resolve/([0-9a-f]{40})$", self.raiz)
            if casado is None:
                raise ValueError(
                    f"HTTP source must be https://huggingface.co/<repo>/resolve/<40-hex commit>: {raiz}"
                )
            self.repositorio, self.revisao = casado.group(1), casado.group(2)
        elif not Path(self.raiz).is_dir():
            raise ValueError(f"source folder not found: {raiz}")

    def _abrir(
        self,
        url: str,
        cabecalhos: dict[str, str] | None = None,
        corpo: bytes | None = None,
        *,
        status_esperado: int | None = None,
        prefixo_content_range: str | None = None,
        limite_bytes: int | None = None,
        cancelar: threading.Event | None = None,
    ):
        """Executa requisição HTTP com backoff exponencial para 429, 5xx, falhas de rede e respostas Range inválidas.

        @param url URL absoluta.
        @param cabecalhos Cabeçalhos extras opcionais.
        @param corpo Corpo POST opcional.
        @param status_esperado Código HTTP exigido antes de ler o corpo (ex.: 206 para Range), ou None.
        @param prefixo_content_range Prefixo exigido no cabeçalho `Content-Range` antes de ler o corpo, ou None.
        @param limite_bytes Teto de bytes lidos do corpo (evita baixar shards inteiros em resposta sem Range), ou None.
        @param cancelar Evento opcional de cancelamento cooperativo (interrompe backoff, tentativas e leitura em fluxo).
        @return tuple[int, dict, bytes] Status, cabeçalhos e bytes da resposta.
        @throws urllib.error.HTTPError Erros 4xx não transitórios.
        @throws RuntimeError Tentativas esgotadas ou cancelamento sinalizado por `cancelar`.
        @llmdoc Usa `_RedirecionadorSemAuth` (não vaza `Authorization` para CDNs de redirecionamento) e valida
                status e `Content-Range` antes de chamar `resp.read()`. Backoff 2, 4, 8… até 60 s, interrompível
                imediatamente por `cancelar.wait()`. Com `cancelar` ativo, lê o corpo em fatias de 1 MiB para abortar
                e liberar memória sem aguardar o fim de um pedaço de 64 MiB.
        """
        ultimo = None
        base_cab = {"User-Agent": "napkin-converter/1"}
        if self._token:
            base_cab["Authorization"] = f"Bearer {self._token}"
        if cabecalhos:
            base_cab.update(cabecalhos)
        for tentativa in range(self.tentativas):
            if cancelar is not None and cancelar.is_set():
                raise RuntimeError(f"HTTP request cancelled: {url}")
            try:
                req = urllib.request.Request(url, data=corpo, headers=base_cab)
                with self._abridor.open(req, timeout=self.tempo_limite) as resp:
                    status = resp.status
                    cab_resp = dict(resp.headers)
                    if status_esperado is not None and status != status_esperado:
                        raise _ErroRespostaHTTP(f"expected HTTP {status_esperado}, got {status}")
                    if prefixo_content_range is not None:
                        faixa = {k.lower(): v for k, v in cab_resp.items()}.get("content-range", "")
                        if not faixa.startswith(prefixo_content_range):
                            raise _ErroRespostaHTTP(
                                f"unexpected Content-Range {faixa!r} (expected prefix {prefixo_content_range!r})"
                            )
                    if limite_bytes is not None:
                        if cancelar is None:
                            dados = resp.read(limite_bytes + 1)
                        else:
                            partes_corpo: list[bytes] = []
                            lidos = 0
                            teto = limite_bytes + 1
                            while lidos < teto:
                                if cancelar.is_set():
                                    raise RuntimeError(f"HTTP request cancelled: {url}")
                                fatia = resp.read(min(1024 * 1024, teto - lidos))
                                if not fatia:
                                    break
                                partes_corpo.append(fatia)
                                lidos += len(fatia)
                            dados = b"".join(partes_corpo)
                        if len(dados) != limite_bytes:
                            raise _ErroRespostaHTTP(f"expected {limite_bytes} bytes, received {len(dados)}")
                    else:
                        dados = resp.read()
                    return status, cab_resp, dados
            except urllib.error.HTTPError as erro:
                if erro.code != 429 and erro.code < 500:
                    raise
                ultimo = erro
            except (_ErroRespostaHTTP, urllib.error.URLError, http.client.HTTPException,
                    ConnectionError, TimeoutError, OSError) as erro:
                ultimo = erro
            espera = min(60, 2 ** (tentativa + 1))
            if cancelar is not None:
                if cancelar.wait(espera):
                    raise RuntimeError(f"HTTP request cancelled: {url}")
            else:
                time.sleep(espera)
        raise RuntimeError(f"HTTP request failed after {self.tentativas} attempts: {url}: {ultimo}")

    def _contar(self, quantidade: int) -> None:
        """Soma bytes lidos sob trava.

        @param quantidade Bytes lidos.
        @return None
        @llmdoc Usado no resumo final e no recibo.
        """
        with self._trava:
            self.bytes_lidos += quantidade

    def ler(self, relativo: str, inicio: int, tamanho: int, *,
            cancelar: threading.Event | None = None) -> bytes:
        """Lê exatamente `tamanho` bytes a partir de `inicio` no arquivo `relativo`.

        @param relativo Caminho relativo à raiz.
        @param inicio Deslocamento inicial em bytes.
        @param tamanho Quantidade exata de bytes.
        @param cancelar Evento opcional de cancelamento cooperativo.
        @return bytes Dados lidos.
        @throws RuntimeError Leitura curta, Range HTTP divergente ou cancelamento sinalizado por `cancelar`.
        @llmdoc Exige status 206, `Content-Range` exato e leitura limitada a `tamanho` bytes antes de `read()`. A
                requisição HTTP ocupa uma vaga do semáforo global da fonte enquanto dura.
        """
        if cancelar is not None and cancelar.is_set():
            raise RuntimeError(f"read cancelled: {relativo}@{inicio}")
        if tamanho == 0:
            return b""
        if not self.http:
            with open(Path(self.raiz) / relativo, "rb") as arquivo:
                arquivo.seek(inicio)
                dados = arquivo.read(tamanho)
            if len(dados) != tamanho:
                raise RuntimeError(f"short read in {relativo}@{inicio}: got {len(dados)} of {tamanho} bytes")
            self._contar(tamanho)
            return dados
        url = f"{self.raiz}/{relativo}"
        with self._vagas_http:
            if cancelar is not None and cancelar.is_set():
                raise RuntimeError(f"read cancelled: {relativo}@{inicio}")
            _, _, dados = self._abrir(
                url,
                {"Range": f"bytes={inicio}-{inicio + tamanho - 1}"},
                status_esperado=206,
                prefixo_content_range=f"bytes {inicio}-{inicio + tamanho - 1}/",
                limite_bytes=tamanho,
                cancelar=cancelar,
            )
        self._contar(tamanho)
        return dados

    def ler_arquivo(self, relativo: str) -> bytes:
        """Lê um arquivo pequeno inteiro (config, índice, tokenizador).

        @param relativo Caminho relativo à raiz.
        @return bytes Conteúdo completo.
        @throws RuntimeError Status diferente de 200 no modo HTTP.
        @llmdoc Conta os bytes lidos no total da execução.
        """
        if not self.http:
            dados = (Path(self.raiz) / relativo).read_bytes()
            self._contar(len(dados))
            return dados
        status, _, dados = self._abrir(f"{self.raiz}/{relativo}")
        if status != 200:
            raise RuntimeError(f"{relativo}: HTTP status {status}")
        self._contar(len(dados))
        return dados

    def ler_em_blocos(self, relativo: str, inicio: int, tamanho: int, bloco: int):
        """Gera blocos em ordem com até `self.conexoes` leituras paralelas em voo.

        @param relativo Caminho relativo à raiz.
        @param inicio Byte inicial.
        @param tamanho Total de bytes a ler.
        @param bloco Tamanho máximo de cada bloco.
        @return Iterator[bytes] Blocos em ordem sequencial.
        @llmdoc Mantém vazão próxima ao teto da conexão mesmo em HTTP Range de alta latência.
        """
        faixas = [(inicio + d, min(bloco, tamanho - d)) for d in range(0, tamanho, bloco)]
        if not faixas:
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.conexoes) as leitor:
            pendentes = [leitor.submit(self.ler, relativo, *f) for f in faixas[:self.conexoes]]
            proxima = len(pendentes)
            while pendentes:
                atual = pendentes.pop(0).result()
                if proxima < len(faixas):
                    pendentes.append(leitor.submit(self.ler, relativo, *faixas[proxima]))
                    proxima += 1
                yield atual

    def listar(self) -> list[str]:
        """Lista os arquivos da fonte (pasta local ou revisão fixada na API do Hugging Face).

        @return list[str] Caminhos relativos ordenados.
        @throws RuntimeError Se a API do Hugging Face devolver revisão diferente da pedida.
        @llmdoc Sem consulta `paths-info`/LFS nem cálculo de SHA-256.
        """
        if not self.http:
            raiz = Path(self.raiz)
            return sorted(p.relative_to(raiz).as_posix() for p in raiz.rglob("*") if p.is_file())
        api = f"https://huggingface.co/api/models/{self.repositorio}/revision/{self.revisao}"
        _, _, dados = self._abrir(api)
        info = json.loads(dados)
        if info.get("sha") != self.revisao:
            raise RuntimeError(f"Hugging Face API returned revision {info.get('sha')}, expected {self.revisao}")
        return sorted(s["rfilename"] for s in info["siblings"])


def ler_cabecalho(fonte: Fonte, relativo: str) -> tuple[dict | None, list[TensorFonte], int]:
    """Lê e valida o cabeçalho safetensors de um shard da fonte.

    @param fonte Fonte de leitura.
    @param relativo Nome do shard.
    @return tuple[dict | None, list[TensorFonte], int] `(metadados, tensores ordenados, tamanho total)`.
    @throws ValueError Cabeçalho acima do limite, dtype desconhecido ou offsets inconsistentes.
    @llmdoc Verifica cobertura contígua sem buracos nem sobreposições.
    """
    tamanho = struct.unpack("<Q", fonte.ler(relativo, 0, 8))[0]
    if tamanho > LIMITE_CABECALHO:
        raise ValueError(f"header of {relativo} too large ({tamanho} bytes)")
    bruto = json.loads(fonte.ler(relativo, 8, tamanho))
    metadados = bruto.pop("__metadata__", None)
    tensores: list[TensorFonte] = []
    for nome, d in bruto.items():
        if d["dtype"] not in TAMANHO_DTYPE:
            raise ValueError(f"unknown dtype {d['dtype']} in {nome}")
        a, b = d["data_offsets"]
        if b - a != math.prod(d["shape"]) * TAMANHO_DTYPE[d["dtype"]]:
            raise ValueError(f"byte length of {nome} does not match shape {d['shape']} {d['dtype']}")
        tensores.append(TensorFonte(nome, d["dtype"], tuple(d["shape"]), relativo, 8 + tamanho + a, b - a))
    tensores.sort(key=lambda t: t.inicio)
    posicao = 8 + tamanho
    for t in tensores:
        if t.inicio != posicao:
            raise ValueError(f"gap or overlap in {relativo} before {t.nome}")
        posicao += t.bytes
    return metadados, tensores, posicao


def conferir_config(config: dict) -> dict:
    """Confere que o `config.json` é o Qwen4-35B-A3B Quark esperado pelo conversor.

    @param config Dicionário decodificado de `config.json`.
    @return dict `text_config` validado.
    @throws ValueError Modelo, receita Quark ou exportação fora do contrato.
    @llmdoc Exige `qwen4_moe`, Quark MXFP4 grupo 32 `even`/`half_even`, `real_quantized`/`reorder` e sem
            `layer_quant_config` (indicando tabela n-gram ainda em BF16).
    """
    if config.get("model_type") != "qwen4_moe":
        raise ValueError(f"model_type {config.get('model_type')!r}: converter expects 'qwen4_moe'")
    quant = config.get("quantization_config") or {}
    peso = quant.get("global_quant_config", {}).get("weight", {})
    esperado = {
        "dtype": "fp4", "qscheme": "per_group", "group_size": 32, "scale_format": "e8m0",
        "scale_calculation_mode": "even", "round_method": "half_even", "is_dynamic": False,
    }
    if quant.get("quant_method") != "quark" or {k: peso.get(k) for k in esperado} != esperado:
        raise ValueError(f"unexpected Quark recipe: {peso}")
    exportacao = quant.get("export", {})
    if exportacao.get("weight_format") != "real_quantized" or exportacao.get("pack_method") != "reorder":
        raise ValueError(f"unexpected Quark export settings: {exportacao}")
    if quant.get("layer_quant_config"):
        raise ValueError("source already contains layer_quant_config; expected unconverted BF16 n-gram checkpoint")
    return config["text_config"]


def planejar(fonte: Fonte, *, fatia_linhas: int | None = None, filtro: str | None = None) -> Plano:
    """Monta e valida o plano completo de conversão a partir dos metadados da fonte.

    @param fonte Fonte de leitura.
    @param fatia_linhas None (conversão completa) ou número de linhas por tensor (para testes por fatia).
    @param filtro None ou regex sobre o nome do tensor (usado com `fatia_linhas`).
    @return Plano Plano validado.
    @throws ValueError Divergência entre índice e cabeçalhos, forma inesperada ou nomes duplicados.
    @llmdoc Mesmas regras de mapeamento da F4: `shared_expert` BF16 -> MXFP4, 128 partes n-gram BF16 -> FP8,
            `weight_scale` única no shard da `shard_0`, torre visual descartada.
    """
    if fatia_linhas is not None and fatia_linhas < 1:
        raise ValueError("slice lines must be positive")
    config = json.loads(fonte.ler_arquivo("config.json"))
    texto = conferir_config(config)
    indice = json.loads(fonte.ler_arquivo("model.safetensors.index.json"))
    mapa = indice["weight_map"]
    arquivos = fonte.listar()
    shards_fonte = sorted(set(mapa.values()))
    if [a for a in arquivos if a.endswith(".safetensors")] != shards_fonte:
        raise ValueError("safetensors files in index differ from source listing")
    oculto = texto["hidden_size"]
    intermediario = texto["shared_expert_intermediate_size"]
    largura_ngram = texto["ple_embed_dim"] // ((texto["ngram_size"] - 1) * texto["heads_per_ngram"])
    formas_compartilhado = {
        "gate": (intermediario, oculto),
        "up": (intermediario, oculto),
        "down": (oculto, intermediario),
    }
    regex = re.compile(filtro) if filtro else None
    shards: list[ShardSaida] = []
    partes: dict[int, TensorFonte] = {}
    vistos: set[str] = set()
    compartilhados: set[tuple[int, str]] = set()
    descartados: list[TensorFonte] = []
    for arquivo in shards_fonte:
        metadados, tensores, tamanho = ler_cabecalho(fonte, arquivo)
        saida: list[TensorSaida] = []
        intacto = True
        for t in tensores:
            if mapa.get(t.nome) != arquivo:
                raise ValueError(f"{t.nome} is in {arquivo} but index maps it to {mapa.get(t.nome)}")
            vistos.add(t.nome)
            if t.nome.endswith(".weight_scale") and RE_COMPARTILHADO.match(t.nome.removesuffix("_scale")):
                raise ValueError(f"source already has shared_expert weight_scale: {t.nome}")
            ngram, compartilhado = RE_NGRAM.match(t.nome), RE_COMPARTILHADO.match(t.nome)
            if ngram:
                if t.dtype != "BF16" or len(t.forma) != 2 or t.forma[1] != largura_ngram:
                    raise ValueError(f"n-gram part outside BF16 [L, {largura_ngram}]: {t.nome} {t.dtype} {t.forma}")
                partes[int(ngram.group(1))] = t
                saida.append(TensorSaida(t.nome, "F8_E4M3", t.forma, "fp8_ngram", t))
                intacto = False
            elif compartilhado:
                esperada = formas_compartilhado[compartilhado.group(2)]
                if t.dtype != "BF16" or t.forma != esperada:
                    raise ValueError(f"shared_expert outside BF16 {esperada}: {t.nome} {t.dtype} {t.forma}")
                compartilhados.add((int(compartilhado.group(1)), compartilhado.group(2)))
                linhas, entrada = t.forma
                saida.append(TensorSaida(t.nome, "U8", (linhas, entrada // 2), "mxfp4_peso", t))
                saida.append(TensorSaida(t.nome + "_scale", "U8", (linhas, entrada // 32), "mxfp4_escala", t))
                intacto = False
            elif t.nome.startswith(PREFIXO_VISUAL):
                descartados.append(t)
                intacto = False
            else:
                saida.append(TensorSaida(t.nome, t.dtype, t.forma, "copia", t))
        if saida:
            shards.append(ShardSaida(arquivo, metadados, saida, intacto, tamanho))
    if vistos != set(mapa):
        raise ValueError(f"index tensors missing from headers: {sorted(set(mapa) - vistos)[:5]}")
    numeros = sorted(partes)
    if numeros != list(range(texto["split_ngram_parts"])):
        raise ValueError(f"n-gram parts not contiguous 0..{texto['split_ngram_parts'] - 1}")
    linhas_parte = partes[0].forma[0]
    if any(partes[n].forma[0] != linhas_parte for n in numeros[:-1]) or partes[numeros[-1]].forma[0] > linhas_parte:
        raise ValueError("n-gram intermediate part row counts mismatch")
    esperados = {(c, m) for c in range(texto["num_hidden_layers"]) for m in ("gate", "up", "down")}
    if compartilhados != esperados:
        raise ValueError(f"found {len(compartilhados)} shared_expert weights, expected {len(esperados)}")
    for s in shards:
        if any(t.origem is partes[0] for t in s.tensores):
            s.tensores.append(TensorSaida(NOME_ESCALA_NGRAM, "BF16", (1,), "escala_ngram", None))
    if fatia_linhas is not None:
        shards = _recortar_fatia(shards, fatia_linhas, regex)
    nomes = [t.nome for s in shards for t in s.tensores]
    if len(nomes) != len(set(nomes)):
        raise ValueError("duplicate output tensor name")
    pequenos = [
        a for a in arquivos
        if not a.endswith(".safetensors") and a != "model.safetensors.index.json" and not a.startswith(".")
    ]
    return Plano(config, indice, shards, [partes[n] for n in numeros], pequenos, fatia_linhas, descartados)


def _recortar_fatia(shards: list[ShardSaida], linhas: int, regex: re.Pattern | None) -> list[ShardSaida]:
    """Reduz o plano às primeiras `linhas` de cada tensor filtrado (para testes em CPU).

    @param shards Shards do plano completo.
    @param linhas Máximo de linhas por tensor.
    @param regex Regex opcional sobre o nome de origem.
    @return list[ShardSaida] Shards recortados (nenhum intacto).
    @throws ValueError Se o filtro não selecionar nenhum tensor.
    @llmdoc Garante que `NOME_ESCALA_NGRAM` acompanhe a `shard_0`.
    """
    novos: list[ShardSaida] = []
    for s in shards:
        escolhidos: list[TensorSaida] = []
        for t in s.tensores:
            if t.transformacao == "escala_ngram":
                continue
            if regex is not None and not regex.search(t.origem.nome):
                continue
            forma = t.forma if not t.forma else (min(t.forma[0], linhas),) + tuple(t.forma[1:])
            escolhidos.append(TensorSaida(t.nome, t.dtype, forma, t.transformacao, t.origem))
        if any(t.transformacao == "fp8_ngram" and RE_NGRAM.match(t.nome).group(1) == "0" for t in escolhidos):
            escolhidos.append(TensorSaida(NOME_ESCALA_NGRAM, "BF16", (1,), "escala_ngram", None))
        if escolhidos:
            novos.append(ShardSaida(s.arquivo, s.metadados, escolhidos, False, s.bytes_fonte))
    if not novos:
        raise ValueError("slice filter matched no tensors")
    return novos


def bytes_origem(t: TensorSaida) -> int:
    """Bytes de origem lidos para produzir `t`.

    @param t TensorSaida com `origem` não nula.
    @return int Quantidade de bytes de origem.
    @llmdoc Igual a `origem.bytes` na conversão completa; proporcional às linhas na fatia.
    """
    o = t.origem
    if not o.forma:
        return o.bytes
    return t.forma[0] * (o.bytes // o.forma[0])


@dataclass
class CorridaCopia:
    """Tensores consecutivos e contíguos copiados numa única faixa HTTP Range."""

    arquivo: str
    inicio: int
    bytes: int
    membros: list[TensorSaida]


def corridas_de_copia(tensores: list[TensorSaida]) -> list:
    """Agrupa cópias consecutivas e contíguas na origem em uma leitura única.

    @param tensores Lista de `TensorSaida` do shard.
    @return list Lista com `CorridaCopia` e `TensorSaida` na mesma ordem.
    @llmdoc Evita milhares de idas e voltas HTTP para tensores pequenos adjacentes.
    """
    itens: list = []
    for t in tensores:
        if t.transformacao != "copia":
            itens.append(t)
            continue
        anterior = itens[-1] if itens else None
        if (isinstance(anterior, CorridaCopia) and anterior.arquivo == t.origem.arquivo
                and anterior.inicio + anterior.bytes == t.origem.inicio):
            anterior.bytes += bytes_origem(t)
            anterior.membros.append(t)
        else:
            itens.append(CorridaCopia(t.origem.arquivo, t.origem.inicio, bytes_origem(t), [t]))
    return itens


def montar_cabecalho(shard: ShardSaida) -> bytes:
    """Monta o cabeçalho safetensors alinhado a 8 bytes.

    @param shard Shard de saída.
    @return bytes Prefixo de 8 bytes + JSON UTF-8 preenchido com espaços até múltiplo de 8.
    @llmdoc Preserva `__metadata__` da origem e a ordem dos tensores no plano.
    """
    cabecalho: dict = {}
    posicao = 0
    if shard.metadados is not None:
        cabecalho["__metadata__"] = shard.metadados
    for t in shard.tensores:
        cabecalho[t.nome] = {"dtype": t.dtype, "shape": list(t.forma), "data_offsets": [posicao, posicao + t.bytes]}
        posicao += t.bytes
    texto = json.dumps(cabecalho, separators=(",", ":")).encode("utf-8")
    texto += b" " * (-len(texto) % 8)
    return struct.pack("<Q", len(texto)) + texto


class Progresso:
    """Barra de progresso numa linha só do terminal, para leituras longas, segura entre threads."""

    def __init__(self, rotulo: str, total: int) -> None:
        """Começa a barra.

        @param rotulo Texto antes dos números.
        @param total Bytes esperados.
        @return None
        @llmdoc Só desenha com o terminal interativo (`isatty`); em log redirecionado fica calada e quem chama imprime
                as linhas de conclusão. Uma trava protege a soma e a escrita, porque os shards em paralelo dividem a
                mesma barra.
        """
        self.rotulo = rotulo
        self.total = total
        self.feito = 0
        self.inicio = time.time()
        self.ultimo = 0.0
        self.ativo = sys.stdout.isatty()
        self._trava = threading.Lock()

    def avancar(self, quantidade: int) -> None:
        """Soma bytes e redesenha no máximo duas vezes por segundo.

        @param quantidade Bytes processados.
        @return None
        @llmdoc Usa `\\r` para reescrever a mesma linha.
        """
        with self._trava:
            self.feito += quantidade
            agora = time.time()
            if not self.ativo or agora - self.ultimo < 0.5:
                return
            self.ultimo = agora
            decorrido = max(agora - self.inicio, 1e-6)
            print(f"\r{self.rotulo}: {self.feito / GIB:.2f}/{self.total / GIB:.2f} GiB "
                  f"({100 * self.feito / max(self.total, 1):.0f}%), {self.feito / decorrido / 1024**2:.1f} MB/s   ",
                  end="", flush=True)

    def imprimir(self, texto: str) -> None:
        """Imprime uma linha permanente acima da barra.

        @param texto Linha a imprimir.
        @return None
        @llmdoc Apaga a barra, imprime a linha e deixa a barra ser redesenhada no próximo `avancar`.
        """
        with self._trava:
            if self.ativo:
                print("\r" + " " * 100 + "\r", end="")
            print(texto, flush=True)
            self.ultimo = 0.0

    def terminar(self) -> None:
        """Apaga a linha da barra, para a linha final de quem chama ocupar o lugar.

        @return None
        @llmdoc Sem efeito fora do terminal interativo.
        """
        with self._trava:
            if self.ativo:
                print("\r" + " " * 100 + "\r", end="", flush=True)


def tamanho_shard_saida(shard: ShardSaida) -> int:
    """Bytes do arquivo de saída de um shard.

    @param shard Shard do plano.
    @return int Tamanho da cópia integral, ou cabeçalho mais dados.
    @llmdoc Mesma conta de `escrever_shard`.
    """
    return shard.bytes_fonte if shard.intacto else len(montar_cabecalho(shard)) + shard.bytes_dados


def pico_disco(plano: Plano, pronto, cache: dict[str, int], paralelo: int) -> int:
    """Simula o maior espaço em disco ocupado pela conversão restante, com o cache local da tabela n-gram.

    @param plano Plano validado.
    @param pronto Função que diz se um shard já está gravado.
    @param cache Bytes de cache por parte n-gram (nome de origem -> bytes); partes fora do dicionário vêm da rede.
    @param paralelo Shards gravados ao mesmo tempo.
    @return int Pico de bytes ocupados pelo cache e pelos shards ainda não gravados.
    @llmdoc O cache inteiro existe ao fim da primeira passada; cada shard gravado soma o tamanho dele e libera o
            cache das partes que consumiu. Como os shards com a tabela vêm primeiro, o cache encolhe enquanto a saída
            FP8 (metade do BF16) cresce. Com shards em paralelo, até `paralelo - 1` shards a mais podem estar em
            gravação antes de liberarem o cache: a simulação em ordem soma essa margem com os maiores shards restantes.
    """
    restantes = [s for s in plano.shards if not pronto(s)]
    ocupado = sum(cache.values())
    pico = ocupado
    for s in restantes:
        pico = max(pico, ocupado + tamanho_shard_saida(s))
        ocupado += tamanho_shard_saida(s)
        ocupado -= sum(cache.get(t.origem.nome, 0) for t in s.tensores if t.transformacao == "fp8_ngram")
    margem = sum(sorted((tamanho_shard_saida(s) for s in restantes), reverse=True)[:max(paralelo - 1, 0)])
    return pico + margem


def caminho_cache_ngram(pasta_cache: Path, nome: str) -> Path:
    """Arquivo do cache local de uma parte BF16 da tabela n-gram.

    @param pasta_cache Pasta do cache (`PASTA_CACHE_NGRAM` dentro da pasta de saída).
    @param nome Nome do tensor de origem (`...ngram_embedding.shard_<n>.weight`).
    @return Path `<pasta_cache>/shard_<n>.bf16`.
    @throws ValueError Se o nome não for de uma parte da tabela.
    @llmdoc O conteúdo são os bytes de origem exatos (`bytes_origem`), sem cabeçalho.
    """
    casado = RE_NGRAM.match(nome)
    if casado is None:
        raise ValueError(f"not an n-gram part: {nome}")
    return pasta_cache / f"shard_{casado.group(1)}.bf16"


def cache_completo(caminho: Path, tamanho: int) -> bool:
    """Diz se o arquivo do cache existe com o tamanho exato.

    @param caminho Arquivo do cache.
    @param tamanho Bytes esperados.
    @return bool Verdadeiro só com o arquivo completo.
    @llmdoc O arquivo só ganha o nome final depois de completo (escrita em `.parcial` + `os.replace`).
    """
    return caminho.is_file() and caminho.stat().st_size == tamanho


def ler_local_em_blocos(caminho: Path, bloco: int):
    """Gera os blocos de um arquivo local.

    @param caminho Arquivo.
    @param bloco Bytes por bloco.
    @return Iterator[bytes] Blocos em ordem.
    @llmdoc Usado para ler o cache da tabela n-gram na segunda passada.
    """
    with caminho.open("rb") as arquivo:
        while dados := arquivo.read(bloco):
            yield dados


def medir_amax_ngram(fonte: Fonte, plano: Plano, estado: dict, gravar_estado, bloco: int,
                     pasta_cache: Path | None) -> float:
    """Primeira passada: mede o `amax` global das partes BF16 da tabela n-gram e guarda cada parte no cache local.

    @param fonte Fonte de leitura.
    @param plano Plano validado.
    @param estado Dicionário de estado de retomada.
    @param gravar_estado Callback sem argumentos que persiste o estado.
    @param bloco Bytes por bloco lido.
    @param pasta_cache Pasta do cache local, ou None para não guardar (a segunda passada baixa de novo).
    @return float Maior módulo global (exato em BF16 e FP32).
    @throws ValueError Se algum valor da tabela for não finito.
    @llmdoc Usa `uint16` sem sinal (`bits & 0x7FFF`) cuja ordem numérica é monotônica para BF16 finitos,
            tornando o cálculo do `amax` ainda mais rápido e 100% exato. Com cache, cada parte é gravada em
            `<parte>.parcial` durante a leitura e só ganha o nome final (com `fsync`) antes de o `amax` dela entrar
            no estado: parte com `amax` no estado e sem cache completo (retomada de uma execução sem cache) é lida
            da rede na segunda passada.
    """
    amax = estado.setdefault("amax_ngram", {})
    escolhidas = {t.origem.nome: t for s in plano.shards for t in s.tensores if t.transformacao == "fp8_ngram"}
    total_partes = len(escolhidas)
    feitas = sum(1 for n in escolhidas if n in amax)
    for parte in plano.partes_ngram:
        if parte.nome not in escolhidas or parte.nome in amax:
            continue
        maior_u16 = np.uint16(0)
        inicio = time.time()
        tamanho = bytes_origem(escolhidas[parte.nome])
        progresso = Progresso(f"n-gram [{feitas + 1}/{total_partes}]", tamanho)
        destino = caminho_cache_ngram(pasta_cache, parte.nome) if pasta_cache is not None else None
        parcial = destino.with_suffix(".parcial") if destino is not None else None
        arquivo = parcial.open("wb") if parcial is not None else None
        try:
            for dados in fonte.ler_em_blocos(parte.arquivo, parte.inicio, tamanho, bloco):
                u16 = np.frombuffer(dados, dtype="<u2")
                if bf16_tem_nao_finito(u16):
                    raise ValueError(f"non-finite value in {parte.nome}")
                bloco_max = (u16 & np.uint16(0x7FFF)).max()
                if bloco_max > maior_u16:
                    maior_u16 = bloco_max
                if arquivo is not None:
                    arquivo.write(dados)
                progresso.avancar(len(dados))
            if arquivo is not None:
                arquivo.flush()
                os.fsync(arquivo.fileno())
        finally:
            if arquivo is not None:
                arquivo.close()
        if parcial is not None:
            os.replace(parcial, destino)
        progresso.terminar()
        maior = float(bf16_para_f32(np.array([maior_u16], dtype=np.uint16))[0])
        amax[parte.nome] = maior
        feitas += 1
        gravar_estado()
        print(f"n-gram amax [{feitas}/{total_partes}] {parte.nome}: {maior!r} ({time.time() - inicio:.1f} s"
              f"{', cached' if destino is not None else ''})", flush=True)
    return max(amax[n] for n in escolhidas)


def _livre(pasta: Path) -> int:
    """Retorna bytes livres no volume da pasta.

    @param pasta Caminho existente.
    @return int Bytes livres.
    @llmdoc Wrapper de `shutil.disk_usage`.
    """
    return shutil.disk_usage(pasta).free


def escrever_shard(fonte: Fonte, shard: ShardSaida, pasta: Path, escala_u16: int | None, lut_fp8: np.ndarray | None,
                   bloco: int, piso_livre: int, pasta_cache: Path | None, progresso: Progresso) -> dict:
    """Grava um shard de saída (cópia integral ou reescrito com MXFP4/FP8 via LUT) de forma atômica.

    @param fonte Fonte de leitura.
    @param shard Shard do plano.
    @param pasta Diretório de destino.
    @param escala_u16 Padrão `uint16` da escala BF16 da tabela n-gram (ou None se sem n-gram).
    @param lut_fp8 LUT `(65536,) uint8` para conversão `BF16 -> FP8` (ou None se sem n-gram).
    @param bloco Bytes por leitura em streaming.
    @param piso_livre Bytes mínimos livres exigidos após o shard.
    @param pasta_cache Pasta do cache local da tabela n-gram, ou None.
    @param progresso Barra compartilhada pelos shards em paralelo (soma os bytes gravados e recebe a linha final).
    @return dict Recibo do shard gravado (`arquivo`, `bytes`, `intacto`, `convertidos`).
    @throws RuntimeError Disco insuficiente, tamanho gravado divergente ou E8M0 acima de `E8M0_MAXIMO_KERNEL`.
    @llmdoc Escreve em `<shard>.parcial`, faz `fsync` e troca atomicamente com `os.replace`, sem cálculo de SHA-256.
            Cada parte n-gram vem do cache local quando ele está completo, e da rede quando não; o cache das partes
            do shard é apagado só depois do `os.replace`. Roda em paralelo com outros shards: só toca arquivos dele.
    """
    destino = pasta / shard.arquivo
    parcial = pasta / (shard.arquivo + ".parcial")
    cabecalho = b"" if shard.intacto else montar_cabecalho(shard)
    total = shard.bytes_fonte if shard.intacto else len(cabecalho) + shard.bytes_dados
    if _livre(pasta) - total < piso_livre:
        raise RuntimeError(
            f"insufficient disk space: {_livre(pasta) / GIB:.2f} GiB free, {shard.arquivo} needs "
            f"{total / GIB:.2f} GiB and floor is {piso_livre / GIB:.2f} GiB"
        )
    convertidos: list[dict] = []
    usados_cache: list[Path] = []
    inicio = time.time()
    with open(parcial, "wb") as saida:
        if shard.intacto:
            for dados in fonte.ler_em_blocos(shard.arquivo, 0, shard.bytes_fonte, bloco):
                saida.write(dados)
                progresso.avancar(len(dados))
        else:
            saida.write(cabecalho)
            progresso.avancar(len(cabecalho))
            mxfp4: dict[str, tuple[bytes, bytes]] = {}
            for item in corridas_de_copia(shard.tensores):
                if isinstance(item, CorridaCopia):
                    for dados in fonte.ler_em_blocos(item.arquivo, item.inicio, item.bytes, bloco):
                        saida.write(dados)
                        progresso.avancar(len(dados))
                    continue
                t = item
                if t.transformacao == "escala_ngram":
                    if escala_u16 is None:
                        raise RuntimeError("missing n-gram FP8 scale when writing scale tensor")
                    saida.write(struct.pack("<H", escala_u16))
                    progresso.avancar(2)
                elif t.transformacao == "fp8_ngram":
                    if lut_fp8 is None:
                        raise RuntimeError("missing n-gram FP8 LUT when writing n-gram tensor")
                    largura = t.forma[1]
                    linhas_bloco = max(1, bloco // (2 * largura))
                    cache = caminho_cache_ngram(pasta_cache, t.origem.nome) if pasta_cache is not None else None
                    if cache is not None and cache_completo(cache, bytes_origem(t)):
                        blocos = ler_local_em_blocos(cache, linhas_bloco * 2 * largura)
                        usados_cache.append(cache)
                    else:
                        blocos = fonte.ler_em_blocos(t.origem.arquivo, t.origem.inicio, bytes_origem(t),
                                                     linhas_bloco * 2 * largura)
                    for dados in blocos:
                        u16 = np.frombuffer(dados, dtype="<u2")
                        saida.write(quantizar_fp8_por_tensor_bf16(u16, lut_fp8).tobytes())
                        progresso.avancar(len(dados) // 2)
                    convertidos.append({"nome": t.nome, "transformacao": t.transformacao, "bytes": t.bytes})
                else:
                    if t.origem.nome not in mxfp4:
                        dados = fonte.ler(t.origem.arquivo, t.origem.inicio, bytes_origem(t))
                        u16 = np.frombuffer(dados, dtype="<u2").reshape(-1, t.origem.forma[1])
                        peso, escala = quantizar_mxfp4_bf16(u16)
                        maior = int(escala.max())
                        if maior > E8M0_MAXIMO_KERNEL:
                            raise RuntimeError(f"E8M0 {maior} exceeds kernel limit {E8M0_MAXIMO_KERNEL} in {t.origem.nome}")
                        mxfp4[t.origem.nome] = (peso.tobytes(), escala.tobytes())
                    peso_b, escala_b = mxfp4[t.origem.nome]
                    dados_out = peso_b if t.transformacao == "mxfp4_peso" else escala_b
                    saida.write(dados_out)
                    progresso.avancar(len(dados_out))
                    convertidos.append({"nome": t.nome, "transformacao": t.transformacao, "bytes": t.bytes})
        saida.flush()
        os.fsync(saida.fileno())
    if parcial.stat().st_size != total:
        raise RuntimeError(f"{shard.arquivo}: wrote {parcial.stat().st_size} bytes, expected {total}")
    os.replace(parcial, destino)
    for cache in usados_cache:
        cache.unlink()
    progresso.imprimir(f"shard {shard.arquivo}: {total / GIB:.3f} GiB in {time.time() - inicio:.1f} s"
                       f"{' (copy)' if shard.intacto else ' (converted)'}"
                       f"{f', {len(usados_cache)} n-gram parts from the local cache' if usados_cache else ''}")
    return {
        "arquivo": shard.arquivo,
        "bytes": total,
        "intacto": shard.intacto,
        "convertidos": convertidos,
    }


def copiar_pequenos(fonte: Fonte, plano: Plano, pasta: Path) -> dict[str, int]:
    """Copia `config.json`, tokenizador e arquivos pequenos, promovendo `tokenizer-compat/` para a raiz.

    @param fonte Fonte de leitura.
    @param plano Plano validado.
    @param pasta Pasta de saída.
    @return dict[str, int] Mapa caminho relativo -> tamanho em bytes gravado.
    @throws ValueError Se `tokenizer-compat/` estiver incompleto ou com `chat_template` divergente.
    @llmdoc Injeta o texto de `chat_template.jinja` em `tokenizer_config.json` da raiz e guarda os arquivos
            homônimos originais da raiz com sufixo `.tiktoken` para evitar sobrescrita dependente da ordenação.
    """
    gravados: dict[str, int] = {}
    faltam = [a for a in ARQUIVOS_TOKENIZADOR_COMPAT if f"tokenizer-compat/{a}" not in plano.arquivos_pequenos]
    if faltam:
        raise ValueError(f"tokenizer-compat/ missing required files: {faltam}")
    template = fonte.ler_arquivo("tokenizer-compat/chat_template.jinja").decode("utf-8")
    for relativo in plano.arquivos_pequenos:
        dados = fonte.ler_arquivo(relativo)
        if relativo in ARQUIVOS_TOKENIZADOR_COMPAT:
            caminho_orig = Path(relativo)
            alvos = [(f"{caminho_orig.stem}.tiktoken{caminho_orig.suffix}", dados)]
        else:
            alvos = [(relativo, dados)]
        if relativo.startswith("tokenizer-compat/") and relativo.split("/", 1)[1] in ARQUIVOS_TOKENIZADOR_COMPAT:
            raiz = relativo.split("/", 1)[1]
            if raiz == "tokenizer_config.json":
                configuracao = json.loads(dados)
                if configuracao.get("chat_template", template) != template:
                    raise ValueError("tokenizer-compat/tokenizer_config.json contains a conflicting chat_template")
                configuracao["chat_template"] = template
                alvos.append((raiz, (json.dumps(configuracao, indent=2, ensure_ascii=False) + "\n").encode("utf-8")))
            else:
                alvos.append((raiz, dados))
        for alvo, conteudo in alvos:
            caminho = pasta / alvo
            caminho.parent.mkdir(parents=True, exist_ok=True)
            caminho.write_bytes(conteudo)
            gravados[alvo] = len(conteudo)
    return gravados


def gravar_indice(plano: Plano, pasta: Path) -> dict:
    """Grava o `model.safetensors.index.json` final da pasta convertida.

    @param plano Plano validado.
    @param pasta Pasta de destino.
    @return dict Índice gravado.
    @llmdoc Atualiza `metadata.total_size` para a soma real dos bytes convertidos.
    """
    metadados = dict(plano.indice.get("metadata", {}))
    metadados["total_size"] = sum(s.bytes_dados for s in plano.shards)
    indice = {
        "metadata": metadados,
        "weight_map": {t.nome: s.arquivo for s in plano.shards for t in s.tensores},
    }
    (pasta / "model.safetensors.index.json").write_text(
        json.dumps(indice, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return indice


def esperados_torre_visao(config: dict) -> dict[str, tuple[int, ...]]:
    """Deriva do `config.json` os 333 tensores BF16 esperados em `torre_visao.safetensors`.

    @param config Dicionário decodificado de `config.json`.
    @return dict[str, tuple[int, ...]] Mapa nome do tensor -> forma esperada, espelhando `nomes_tensores_torre()`.
    @throws ValueError Se `vision_config` estiver ausente ou divergir das constantes de `dimensoes_torre_visao.h` ou de `text_config.hidden_size`.
    @llmdoc Valida estritamente cada constante fixa de `kernels/native/gfx1151/visao/dimensoes_torre_visao.h`
            (`hidden_size=1152`, `intermediate_size=4304`, `depth=27`, `in_channels=3`, `temporal_patch_size=2`,
            `patch_size=16`, `spatial_merge_size=2`, `num_position_embeddings=2304`, `num_heads=16`), exige
            `out_hidden_size == text_config["hidden_size"]` e garante exatamente 333 tensores.
    """
    texto = config.get("text_config") or {}
    visao = config.get("vision_config")
    if not isinstance(visao, dict):
        raise ValueError("config.json is missing vision_config")
    for chave, valor_esperado in DIMENSOES_TORRE_VISAO_FIXAS.items():
        atual = visao.get(chave)
        if not isinstance(atual, int) or isinstance(atual, bool) or atual != valor_esperado:
            raise ValueError(
                f"vision_config.{chave} is {atual!r}, expected {valor_esperado} (dimensoes_torre_visao.h contract)"
            )
    saida = visao.get("out_hidden_size")
    oculto_llm = texto.get("hidden_size")
    if not isinstance(saida, int) or isinstance(saida, bool) or not isinstance(oculto_llm, int) or isinstance(oculto_llm, bool):
        raise ValueError("config.json is missing integer vision_config.out_hidden_size or text_config.hidden_size")
    if saida != oculto_llm:
        raise ValueError(f"vision_config.out_hidden_size ({saida}) differs from text_config.hidden_size ({oculto_llm})")
    oculto_torre = DIMENSOES_TORRE_VISAO_FIXAS["hidden_size"]
    intermediario = DIMENSOES_TORRE_VISAO_FIXAS["intermediate_size"]
    profundidade = DIMENSOES_TORRE_VISAO_FIXAS["depth"]
    canais = DIMENSOES_TORRE_VISAO_FIXAS["in_channels"]
    quadros_patch = DIMENSOES_TORRE_VISAO_FIXAS["temporal_patch_size"]
    lado_patch = DIMENSOES_TORRE_VISAO_FIXAS["patch_size"]
    juncao = DIMENSOES_TORRE_VISAO_FIXAS["spatial_merge_size"]
    posicoes = DIMENSOES_TORRE_VISAO_FIXAS["num_position_embeddings"]
    largura_juntada = oculto_torre * juncao * juncao
    linhas_qkv = 3 * oculto_torre
    esperados: dict[str, tuple[int, ...]] = {
        "model.visual.patch_embed.proj.weight": (oculto_torre, canais, quadros_patch, lado_patch, lado_patch),
        "model.visual.patch_embed.proj.bias": (oculto_torre,),
        "model.visual.pos_embed.weight": (posicoes, oculto_torre),
    }
    for bloco_idx in range(profundidade):
        prefixo = f"model.visual.blocks.{bloco_idx}."
        esperados[prefixo + "norm1.weight"] = (oculto_torre,)
        esperados[prefixo + "norm1.bias"] = (oculto_torre,)
        esperados[prefixo + "attn.qkv.weight"] = (linhas_qkv, oculto_torre)
        esperados[prefixo + "attn.qkv.bias"] = (linhas_qkv,)
        esperados[prefixo + "attn.proj.weight"] = (oculto_torre, oculto_torre)
        esperados[prefixo + "attn.proj.bias"] = (oculto_torre,)
        esperados[prefixo + "norm2.weight"] = (oculto_torre,)
        esperados[prefixo + "norm2.bias"] = (oculto_torre,)
        esperados[prefixo + "mlp.linear_fc1.weight"] = (intermediario, oculto_torre)
        esperados[prefixo + "mlp.linear_fc1.bias"] = (intermediario,)
        esperados[prefixo + "mlp.linear_fc2.weight"] = (oculto_torre, intermediario)
        esperados[prefixo + "mlp.linear_fc2.bias"] = (oculto_torre,)
    esperados["model.visual.merger.norm.weight"] = (oculto_torre,)
    esperados["model.visual.merger.norm.bias"] = (oculto_torre,)
    esperados["model.visual.merger.linear_fc1.weight"] = (largura_juntada, largura_juntada)
    esperados["model.visual.merger.linear_fc1.bias"] = (largura_juntada,)
    esperados["model.visual.merger.linear_fc2.weight"] = (saida, largura_juntada)
    esperados["model.visual.merger.linear_fc2.bias"] = (saida,)
    if len(esperados) != TENSORES_TORRE_VISAO_ESPERADOS:
        raise ValueError(f"internal error: expected {TENSORES_TORRE_VISAO_ESPERADOS} vision tensors, built {len(esperados)}")
    return esperados


def validar_tensores_visao(config: dict, tensores: list[TensorFonte]) -> list[TensorFonte]:
    """Valida a lista de tensores `model.visual.*` contra o `vision_config` e a ordena alfabeticamente.

    @param config Dicionário decodificado de `config.json`.
    @param tensores Tensores visuais coletados dos cabeçalhos da fonte.
    @return list[TensorFonte] Os 333 tensores validados em ordem alfabética pelo nome.
    @throws ValueError Tensor faltando, sobrando, duplicado, fora de BF16, com forma ou bytes divergentes.
    @llmdoc Garante exatamente o contrato exigido por `kernels/host_win/torre_visao.h::montar_plano_torre_visao` e
            mantém ordem alfabética idêntica a `conversor_torre_visao.py`.
    """
    esperados = esperados_torre_visao(config)
    por_nome: dict[str, TensorFonte] = {}
    for t in tensores:
        if t.nome in por_nome:
            raise ValueError(f"duplicate vision tensor in source: {t.nome}")
        por_nome[t.nome] = t
    faltando = sorted(set(esperados) - set(por_nome))
    if faltando:
        raise ValueError(f"missing {len(faltando)} vision tensors in source (first: {faltando[0]})")
    sobrando = sorted(set(por_nome) - set(esperados))
    if sobrando:
        raise ValueError(f"unexpected {len(sobrando)} vision tensors in source (first: {sobrando[0]})")
    ordenados: list[TensorFonte] = []
    for nome in sorted(esperados):
        t = por_nome[nome]
        forma_esperada = esperados[nome]
        if t.dtype != "BF16":
            raise ValueError(f"vision tensor {nome} has dtype {t.dtype}, expected BF16")
        if t.forma != forma_esperada:
            raise ValueError(f"vision tensor {nome} has shape {t.forma}, expected {forma_esperada}")
        bytes_esperados = 2 * math.prod(forma_esperada)
        if t.bytes != bytes_esperados:
            raise ValueError(f"vision tensor {nome} has {t.bytes} bytes, expected {bytes_esperados}")
        ordenados.append(t)
    return ordenados


def planejar_torre_visao(fonte: Fonte) -> tuple[dict, list[TensorFonte]]:
    """Lê apenas `config.json`, o índice e os cabeçalhos dos shards com `model.visual.*` e valida a torre.

    @param fonte Fonte HTTP Range ou local do checkpoint original.
    @return tuple[dict, list[TensorFonte]] `(config, tensores visuais validados em ordem alfabética)`.
    @throws ValueError Se o checkpoint não for `qwen4_moe` ou não tiver os 333 tensores BF16 esperados.
    @llmdoc Evita ler cabeçalhos dos demais shards de texto/n-gram quando só se quer extrair `torre_visao.safetensors`.
    """
    config = json.loads(fonte.ler_arquivo("config.json"))
    conferir_config(config)
    indice = json.loads(fonte.ler_arquivo("model.safetensors.index.json"))
    mapa = indice.get("weight_map")
    if not isinstance(mapa, dict):
        raise ValueError("model.safetensors.index.json is missing weight_map")
    nomes_visuais = sorted(nome for nome in mapa if nome.startswith(PREFIXO_VISUAL))
    if not nomes_visuais:
        raise ValueError(f"no {PREFIXO_VISUAL}* tensors found in model.safetensors.index.json")
    shards_visuais = sorted({mapa[nome] for nome in nomes_visuais})
    coletados: list[TensorFonte] = []
    for shard in shards_visuais:
        _, tensores, _ = ler_cabecalho(fonte, shard)
        for t in tensores:
            if t.nome.startswith(PREFIXO_VISUAL):
                if mapa.get(t.nome) != shard:
                    raise ValueError(f"{t.nome} is in {shard} but index maps it to {mapa.get(t.nome)}")
                coletados.append(t)
    return config, validar_tensores_visao(config, coletados)


def _agrupar_faixas_visao(tensores: list[TensorFonte]) -> list[tuple[str, int, int]]:
    """Agrupa tensores visuais consecutivos e contíguos na origem em faixas contínuas de leitura.

    @param tensores Tensores na ordem de escrita (alfabética).
    @return list[tuple[str, int, int]] Lista de `(arquivo, inicio, bytes)` preservando exatamente a ordem dos bytes.
    @llmdoc Reduz o número de requisições HTTP Range sem alterar a ordem de saída no `torre_visao.safetensors`.
    """
    faixas: list[tuple[str, int, int]] = []
    for t in tensores:
        if faixas and faixas[-1][0] == t.arquivo and faixas[-1][1] + faixas[-1][2] == t.inicio:
            arq, ini, tam = faixas[-1]
            faixas[-1] = (arq, ini, tam + t.bytes)
        else:
            faixas.append((t.arquivo, t.inicio, t.bytes))
    return faixas


def _montar_cabecalho_torre_visao(tensores: list[TensorFonte], origem: str) -> tuple[bytes, int]:
    """Monta o prefixo safetensors (8 B + JSON alinhado a 8 B) da torre de visão e devolve o total de bytes dos tensores.

    @param tensores Lista validada dos 333 tensores visuais em ordem alfabética.
    @param origem Caminho ou URL da fonte gravado em `__metadata__.origem`.
    @return tuple[bytes, int] `(prefixo_cabecalho, bytes_tensores)`.
    @llmdoc Compartilhado entre a estimativa antecipada de disco em `converter` e a gravação em `extrair_torre_visao`.
    """
    cabecalho: dict = {"__metadata__": {"format": "pt", "origem": origem}}
    deslocamento = 0
    for t in tensores:
        cabecalho[t.nome] = {
            "dtype": t.dtype,
            "shape": list(t.forma),
            "data_offsets": [deslocamento, deslocamento + t.bytes],
        }
        deslocamento += t.bytes
    texto_cab = json.dumps(cabecalho, separators=(",", ":")).encode("utf-8")
    texto_cab += b" " * (-len(texto_cab) % 8)
    return struct.pack("<Q", len(texto_cab)) + texto_cab, deslocamento


def extrair_torre_visao(
    fonte: Fonte,
    pasta_saida: Path,
    *,
    bloco: int = 64 * 1024**2,
    piso_livre: int = 2 * GIB,
    tensores_prontos: tuple[dict, list[TensorFonte]] | None = None,
) -> dict:
    """Extrai em streaming os 333 tensores BF16 da torre de visão para `torre_visao.safetensors` + `torre_visao.json`.

    @param fonte Fonte HTTP Range ou local do checkpoint original.
    @param pasta_saida Diretório onde `torre_visao.safetensors` e `torre_visao.json` serão gravados.
    @param bloco Tamanho máximo de cada pedaço lido por faixa Range (em bytes).
    @param piso_livre Espaço mínimo livre exigido no volume após a gravação (em bytes).
    @param tensores_prontos Opcional `(config, lista de TensorFonte)` já coletada por `planejar()` durante `convert`.
    @return dict Recibo gravado em `torre_visao.json`.
    @throws ValueError Tensores fora do `vision_config` ou `bloco < 1`.
    @throws RuntimeError Disco insuficiente, gravação truncada ou trava concorrente na pasta de saída.
    @llmdoc Compatível byte a byte com `conversor_torre_visao.py` e validado por `torre_visao.h::montar_plano_torre_visao`:
            grava em `torre_visao.safetensors.parcial`, faz `fsync`, confere tamanho final e substitui atomicamente com
            `os.replace`, removendo `.parcial` em qualquer exceção e cancelando futuros pendentes sem esperar backoff
            quando um pedaço falha.
    """
    if bloco < 1:
        raise ValueError("chunk size must be positive")
    pasta_saida = Path(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    with _trava_pasta(pasta_saida):
        inicio_t = time.time()
        if tensores_prontos is None:
            config, tensores = planejar_torre_visao(fonte)
        else:
            config, brutos = tensores_prontos
            tensores = validar_tensores_visao(config, brutos)
        prefixo_cab, deslocamento = _montar_cabecalho_torre_visao(tensores, fonte.raiz)
        total_arquivo = len(prefixo_cab) + deslocamento
        destino = pasta_saida / NOME_SHARD_VISAO
        parcial = pasta_saida / (NOME_SHARD_VISAO + ".parcial")
        parcial.unlink(missing_ok=True)
        if _livre(pasta_saida) - total_arquivo < piso_livre:
            raise RuntimeError(
                f"insufficient disk space: {_livre(pasta_saida) / GIB:.2f} GiB free, {NOME_SHARD_VISAO} needs "
                f"{total_arquivo / GIB:.2f} GiB and floor is {piso_livre / GIB:.2f} GiB"
            )
        faixas_pedacos: list[tuple[str, int, int]] = []
        for arq, ini, tam in _agrupar_faixas_visao(tensores):
            for d in range(0, tam, bloco):
                faixas_pedacos.append((arq, ini + d, min(bloco, tam - d)))
        progresso = Progresso(f"vision tower ({len(tensores)} tensors)", total_arquivo)
        try:
            with open(parcial, "wb") as saida:
                saida.write(prefixo_cab)
                progresso.avancar(len(prefixo_cab))
                trabalhadores = max(1, min(fonte.conexoes, len(faixas_pedacos)))
                cancelar = threading.Event()

                def _ler_pedaco(arq: str, ini: int, tam: int) -> bytes:
                    """Lê um pedaço da fonte verificando o sinal de cancelamento cooperativo.

                    @param arq Caminho relativo do shard na fonte.
                    @param ini Deslocamento inicial em bytes.
                    @param tam Tamanho exato em bytes.
                    @return bytes Dados do pedaço.
                    @throws RuntimeError Se `cancelar` já estiver sinalizado ou a leitura falhar.
                    @llmdoc Repassa `cancelar` diretamente para `Fonte.ler` para abortar backoff e leituras em curso.
                    """
                    if cancelar.is_set():
                        raise RuntimeError(f"vision tower read cancelled: {arq}@{ini}")
                    return fonte.ler(arq, ini, tam, cancelar=cancelar)

                leitor = concurrent.futures.ThreadPoolExecutor(max_workers=trabalhadores)
                pendentes: list[concurrent.futures.Future] = []
                falhou = False
                try:
                    pendentes = [leitor.submit(_ler_pedaco, *f) for f in faixas_pedacos[:trabalhadores]]
                    proxima = len(pendentes)
                    while pendentes:
                        dados = pendentes.pop(0).result()
                        if proxima < len(faixas_pedacos):
                            pendentes.append(leitor.submit(_ler_pedaco, *faixas_pedacos[proxima]))
                            proxima += 1
                        saida.write(dados)
                        progresso.avancar(len(dados))
                except BaseException:
                    falhou = True
                    cancelar.set()
                    for fut in pendentes:
                        fut.cancel()
                    raise
                finally:
                    leitor.shutdown(wait=not falhou, cancel_futures=falhou)
                saida.flush()
                os.fsync(saida.fileno())
            if parcial.stat().st_size != total_arquivo:
                raise RuntimeError(f"{NOME_SHARD_VISAO}: wrote {parcial.stat().st_size} bytes, expected {total_arquivo}")
            os.replace(parcial, destino)
        except BaseException:
            parcial.unlink(missing_ok=True)
            raise
        finally:
            progresso.terminar()
        recibo: dict = {
            "origem": fonte.raiz,
            "shard": str(destino),
            "tensores": len(tensores),
            "bytes_tensores": deslocamento,
            "bytes_arquivo": destino.stat().st_size,
            "segundos_nesta_execucao": round(time.time() - inicio_t, 1),
            "lista": [
                {"nome": t.nome, "forma": list(t.forma), "dtype": t.dtype, "shard_origem": t.arquivo}
                for t in tensores
            ],
        }
        if fonte.http:
            recibo["repositorio"] = fonte.repositorio
            recibo["revisao"] = fonte.revisao
        caminho_recibo = pasta_saida / NOME_RECIBO_VISAO
        recibo_tmp = caminho_recibo.with_suffix(".tmp")
        recibo_tmp.write_text(json.dumps(recibo, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(recibo_tmp, caminho_recibo)
        print(
            f"vision tower ready in {destino}: {recibo['tensores']} tensors, "
            f"{recibo['bytes_tensores'] / (1024**2):.1f} MiB in {recibo['segundos_nesta_execucao']} s",
            flush=True,
        )
        return recibo


def extrair_torre_visao_qwen4(
    pasta_saida: Path,
    *,
    repositorio: str = REPOSITORIO_AMD,
    revisao: str = REVISAO_AMD,
    fonte_url: str | None = None,
    piso_livre_gb: float = 2.0,
    bloco_mib: int = 64,
    conexoes: int = CONEXOES_PADRAO,
) -> dict:
    """Ponto de entrada de alto nível para extrair apenas a torre de visão do Qwen4-35B-A3B.

    @param pasta_saida Pasta de destino onde `torre_visao.safetensors` e `torre_visao.json` serão gravados.
    @param repositorio Repositório Hugging Face de origem.
    @param revisao Commit SHA de 40 hex fixado no catálogo.
    @param fonte_url URL ou pasta local explícita (sobrepõe `repositorio`/`revisao`).
    @param piso_livre_gb Piso mínimo de espaço livre em GiB.
    @param bloco_mib Tamanho do bloco de streaming em MiB.
    @param conexoes Teto de requisições HTTP Range em voo.
    @return dict Recibo gravado em `torre_visao.json`.
    @llmdoc Baixa apenas os ~852 MiB da torre visual via HTTP Range, sem baixar os 42 GiB dos pesos de texto.
    """
    raiz = fonte_url if fonte_url is not None else f"https://huggingface.co/{repositorio}/resolve/{revisao}"
    fonte = Fonte(raiz, conexoes=conexoes)
    return extrair_torre_visao(
        fonte,
        Path(pasta_saida),
        bloco=bloco_mib * 1024**2,
        piso_livre=int(piso_livre_gb * GIB),
    )


def converter(fonte: Fonte, pasta: Path, *, piso_livre: int, bloco: int,
              fatia_linhas: int | None = None, filtro: str | None = None,
              paralelo: int = SHARDS_EM_PARALELO, pasta_visao: Path | None = None) -> dict:
    """Executa a conversão completa (ou por fatias) com retomada segura por shard.

    @param fonte Fonte HTTP Range ou local.
    @param pasta Pasta de saída.
    @param piso_livre Bytes livres mínimos exigidos no volume.
    @param bloco Tamanho do bloco de leitura em bytes.
    @param fatia_linhas Linhas por tensor para prova por fatia, ou None para completo.
    @param filtro Regex de filtro para prova por fatia, ou None.
    @param paralelo Shards gravados ao mesmo tempo.
    @param pasta_visao Pasta separada onde gravar `torre_visao.safetensors` (opcional; None mantém só os pesos de texto).
    @return dict Recibo gravado em `conversao-qwen4.json`.
    @throws ValueError Se `pasta_visao` coincidir com `pasta` ou vier combinado com `fatia_linhas`.
    @throws RuntimeError Estado conflitante ou espaço insuficiente em disco.
    @llmdoc Zero PyTorch: usa LUT 64 KiB para FP8 e NumPy vetorizado para MXFP4. Os shards da segunda passada rodam em
            `paralelo` threads (o NumPy solta o GIL na LUT e o disco e a rede trabalham em paralelo), dividindo as
            conexões HTTP da fonte e uma barra de progresso agregada. Falha num shard cancela os que ainda não
            começaram, espera os que estão em gravação e relança o primeiro erro; os shards já gravados ficam no
            estado para a retomada. O conteúdo de cada shard não depende da ordem: a saída é a mesma do modo serial.
    """
    pasta = Path(pasta)
    if pasta_visao is not None:
        if fatia_linhas is not None:
            raise ValueError("--vision-output cannot be combined with --slice-rows")
        pasta_visao = Path(pasta_visao)
        if os.path.normcase(str(pasta_visao.resolve())) == os.path.normcase(str(pasta.resolve())):
            raise ValueError("vision output folder must be separate from the text weights folder")
    pasta.mkdir(parents=True, exist_ok=True)
    if pasta_visao is not None:
        pasta_visao.mkdir(parents=True, exist_ok=True)
        if os.path.samefile(pasta, pasta_visao):
            raise ValueError("vision output folder must be separate from the text weights folder")
    with _trava_pasta(pasta):
        inicio = time.time()
        plano = planejar(fonte, fatia_linhas=fatia_linhas, filtro=filtro)
        tensores_visao_validados: list[TensorFonte] | None = None
        extra_disco_mesmo_volume = 0
        if pasta_visao is not None:
            tensores_visao_validados = validar_tensores_visao(plano.config, plano.descartados)
            pref_visao, bytes_dados_visao = _montar_cabecalho_torre_visao(tensores_visao_validados, fonte.raiz)
            bytes_arquivo_visao = len(pref_visao) + bytes_dados_visao
            if os.stat(pasta).st_dev == os.stat(pasta_visao).st_dev:
                extra_disco_mesmo_volume = bytes_arquivo_visao
            elif _livre(pasta_visao) - bytes_arquivo_visao < piso_livre:
                raise RuntimeError(
                    f"insufficient disk space in {pasta_visao}: {_livre(pasta_visao) / GIB:.2f} GiB free, "
                    f"{NOME_SHARD_VISAO} needs {bytes_arquivo_visao / GIB:.2f} GiB and floor is {piso_livre / GIB:.2f} GiB"
                )
        identidade = {"versao": VERSAO_CONVERSOR, "fonte": fonte.raiz, "fatia_linhas": fatia_linhas, "filtro": filtro}
        caminho_estado = pasta / NOME_ESTADO
        estado = json.loads(caminho_estado.read_text(encoding="utf-8")) if caminho_estado.exists() else {}
        if estado and estado.get("identidade") != identidade:
            raise RuntimeError(f"conflicting conversion state in {caminho_estado}: {estado.get('identidade')}")
        estado["identidade"] = identidade
        prontos = estado.setdefault("shards", {})

        def gravar_estado() -> None:
            provisorio = caminho_estado.with_suffix(".tmp")
            provisorio.write_text(json.dumps(estado, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(provisorio, caminho_estado)

        def pronto(s: ShardSaida) -> bool:
            r = prontos.get(s.arquivo)
            return r is not None and (pasta / s.arquivo).exists() and (pasta / s.arquivo).stat().st_size == r["bytes"]

        pasta_cache = pasta / PASTA_CACHE_NGRAM
        amax_feitos = estado.get("amax_ngram", {})
        tamanhos_ngram = {t.origem.nome: bytes_origem(t) for s in plano.shards if not pronto(s)
                          for t in s.tensores if t.transformacao == "fp8_ngram"}
        ja_no_cache = {n: b for n, b in tamanhos_ngram.items()
                       if cache_completo(caminho_cache_ngram(pasta_cache, n), b)}
        com_cache = {n: b for n, b in tamanhos_ngram.items() if n in ja_no_cache or n not in amax_feitos}
        ocupado = sum(ja_no_cache.values())
        pico = pico_disco(plano, pronto, com_cache, paralelo) + extra_disco_mesmo_volume
        if _livre(pasta) + ocupado - pico < piso_livre:
            pico_sem = pico_disco(plano, pronto, ja_no_cache, paralelo) + extra_disco_mesmo_volume
            if _livre(pasta) + ocupado - pico_sem < piso_livre:
                raise RuntimeError(
                    f"insufficient disk space: needs {pico_sem / GIB:.2f} GiB at peak, free "
                    f"{(_livre(pasta) + ocupado) / GIB:.2f} GiB, floor {piso_livre / GIB:.2f} GiB"
                )
            print(f"not enough free disk for the n-gram cache ({pico / GIB:.2f} GiB at peak): the n-gram table "
                  "will be downloaded twice", flush=True)
            usar_cache = False
        else:
            usar_cache = True
        gravar_estado()
        pequenos = copiar_pequenos(fonte, plano, pasta)
        escala_u16: int | None = None
        lut_fp8: np.ndarray | None = None
        if usar_cache or ja_no_cache:
            pasta_cache.mkdir(exist_ok=True)
        if plano.partes_ngram and any(t.transformacao == "fp8_ngram" for s in plano.shards for t in s.tensores):
            amax = medir_amax_ngram(fonte, plano, estado, gravar_estado, bloco, pasta_cache if usar_cache else None)
            escala_u16 = escala_fp8_por_tensor_u16(amax)
            lut_fp8 = construir_lut_fp8_bf16(escala_u16)
            valor_escala = float(bf16_para_f32(np.array([escala_u16], dtype=np.uint16))[0])
            estado["escala_ngram"] = {"amax": amax, "bf16_hex": f"{escala_u16:04x}", "valor": valor_escala}
            gravar_estado()
        faltantes = [s for s in plano.shards if not pronto(s)]
        progresso = Progresso(f"converting {len(faltantes)} shards", sum(tamanho_shard_saida(s) for s in faltantes))
        cache_da_passada = pasta_cache if pasta_cache.is_dir() else None
        trava_estado = threading.Lock()

        def gravar_um(s: ShardSaida) -> None:
            """Grava um shard e registra no estado sob trava.

            @param s Shard do plano.
            @return None
            @llmdoc Chamado em paralelo; o estado é um dicionário compartilhado, por isso a trava.
            """
            recibo_shard = escrever_shard(fonte, s, pasta, escala_u16, lut_fp8, bloco, piso_livre, cache_da_passada,
                                          progresso)
            with trava_estado:
                prontos[s.arquivo] = recibo_shard
                gravar_estado()

        with concurrent.futures.ThreadPoolExecutor(max_workers=paralelo) as executor:
            futuros = [executor.submit(gravar_um, s) for s in faltantes]
            erros = []
            for futuro in futuros:
                try:
                    futuro.result()
                except Exception as erro:
                    erros.append(erro)
                    for pendente in futuros:
                        pendente.cancel()
        progresso.terminar()
        if erros:
            raise erros[0]
        if pasta_cache.is_dir():
            shutil.rmtree(pasta_cache)
        indice = gravar_indice(plano, pasta)
        recibo_visao: dict | None = None
        if pasta_visao is not None:
            recibo_visao = extrair_torre_visao(
                fonte,
                pasta_visao,
                bloco=bloco,
                piso_livre=piso_livre,
                tensores_prontos=(plano.config, tensores_visao_validados or plano.descartados),
            )
        descricao_visao = (
            f"extracted: {recibo_visao['tensores']} tensors, {recibo_visao['bytes_tensores']} bytes -> {recibo_visao['shard']}"
            if recibo_visao is not None
            else f"dropped: {len(plano.descartados)} tensors, {sum(t.bytes for t in plano.descartados)} bytes"
        )
        recibo = {
            "identidade": identidade,
            "repositorio": REPOSITORIO_AMD,
            "revisao": REVISAO_AMD,
            "motor_conversao": "numpy-lut64k-sem-torch",
            "receita": {
                "compartilhado": "MXFP4 OCP, block 32, E8M0 even (Quark even_round), element half_even, zero=+0, even low nibble",
                "torre_visual": descricao_visao,
                "tabela_ngram": "FP8 E4M3FN per-tensor, single BF16 scale = bf16(global amax / 448), 64 KiB BF16->FP8 LUT",
                "copiado_bf16": "non-expert, MTP and lm_head remain BF16 (engine quantizes to per-channel INT8 or -fast MXFP4 at load time)",
            },
            "escala_ngram": estado.get("escala_ngram"),
            "amax_ngram": estado.get("amax_ngram"),
            "shards": [prontos[s.arquivo] for s in plano.shards],
            "pequenos": pequenos,
            "total_size": indice["metadata"]["total_size"],
            "bytes_lidos_nesta_execucao": fonte.bytes_lidos,
            "segundos_nesta_execucao": round(time.time() - inicio, 1),
        }
        if recibo_visao is not None:
            recibo["torre_visual"] = {
                "shard": recibo_visao["shard"],
                "tensores": recibo_visao["tensores"],
                "bytes_tensores": recibo_visao["bytes_tensores"],
                "bytes_arquivo": recibo_visao["bytes_arquivo"],
            }
        (pasta / NOME_RECIBO).write_text(json.dumps(recibo, indent=2, sort_keys=True), encoding="utf-8")
        print(f"conversion ready in {pasta}: {recibo['total_size'] / GIB:.3f} GiB tensors, "
              f"{fonte.bytes_lidos / GIB:.3f} GiB read, {recibo['segundos_nesta_execucao']} s", flush=True)
        return recibo


def converter_qwen4(pasta_destino: Path, *, repositorio: str = REPOSITORIO_AMD, revisao: str = REVISAO_AMD,
                    fonte_url: str | None = None, piso_livre_gb: float = 6.0, bloco_mib: int = 64,
                    conexoes: int = CONEXOES_PADRAO, fatia_linhas: int | None = None, filtro: str | None = None,
                    paralelo: int = SHARDS_EM_PARALELO, pasta_visao: Path | None = None) -> dict:
    """Ponto de entrada de alto nível usado por `napkin pull qwen4-35b-a3b`.

    @param pasta_destino Pasta `weights/qwen4-35b-a3b` onde os pesos convertidos serão gravados.
    @param repositorio Repositório Hugging Face de origem.
    @param revisao Commit SHA de 40 hex fixado no catálogo.
    @param fonte_url URL ou caminho local explícito (sobrepõe `repositorio`/`revisao`).
    @param piso_livre_gb Piso mínimo de espaço livre em GiB.
    @param bloco_mib Tamanho do bloco de streaming em MiB.
    @param conexoes Teto de requisições HTTP Range em voo na fonte inteira.
    @param fatia_linhas Opcional para testes por fatia.
    @param filtro Opcional para testes por fatia.
    @param paralelo Shards gravados ao mesmo tempo.
    @param pasta_visao Pasta separada opcional para gravar `torre_visao.safetensors` junto na conversão.
    @return dict Recibo gravado em `conversao-qwen4.json`.
    @llmdoc Mantém a interface limpa para o `napkin.py` sem expor detalhes internos de `Fonte`.
    """
    raiz = fonte_url if fonte_url is not None else f"https://huggingface.co/{repositorio}/resolve/{revisao}"
    fonte = Fonte(raiz, conexoes=conexoes)
    return converter(
        fonte, Path(pasta_destino),
        piso_livre=int(piso_livre_gb * GIB),
        bloco=bloco_mib * 1024**2,
        fatia_linhas=fatia_linhas,
        filtro=filtro,
        paralelo=paralelo,
        pasta_visao=pasta_visao,
    )


def _ler_cabecalho_local(caminho: Path) -> tuple[dict, int]:
    """Lê o cabeçalho JSON de um shard gravado localmente.

    @param caminho Caminho do arquivo `.safetensors`.
    @return tuple[dict, int] `(mapa de tensores, deslocamento base dos dados)`.
    @llmdoc Usado por `conferir`.
    """
    with open(caminho, "rb") as arquivo:
        tamanho = struct.unpack("<Q", arquivo.read(8))[0]
        cabecalho = json.loads(arquivo.read(tamanho))
    cabecalho.pop("__metadata__", None)
    return cabecalho, 8 + tamanho


def conferir(fonte: Fonte, pasta: Path, *, amostra: int = 65536, conexoes: int = 8) -> dict:
    """Confere uma pasta convertida contra o plano e contra amostras relidas da fonte (em NumPy puro).

    @param fonte Fonte original.
    @param pasta Pasta convertida.
    @param amostra Bytes de BF16 verificados por janela (início, meio e fim) de cada parte n-gram.
    @param conexoes Threads de conferência paralela.
    @return dict Resumo com contagens e lista de divergências (vazia quando aprovado).
    @throws RuntimeError Se houver qualquer divergência.
    @llmdoc Mesmo escopo de conferência da F4, sem PyTorch.
    """
    estado = json.loads((pasta / NOME_ESTADO).read_text(encoding="utf-8"))
    identidade = estado["identidade"]
    plano = planejar(fonte, fatia_linhas=identidade["fatia_linhas"], filtro=identidade["filtro"])
    indice = json.loads((pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))
    divergencias: list[str] = []
    tarefas: list = []
    escala_u16: int | None = None
    lut_fp8: np.ndarray | None = None
    if "escala_ngram" in estado:
        escala_u16 = int(estado["escala_ngram"]["bf16_hex"], 16)
        lut_fp8 = construir_lut_fp8_bf16(escala_u16)
    esperado_mapa = {t.nome: s.arquivo for s in plano.shards for t in s.tensores}
    if indice["weight_map"] != esperado_mapa:
        divergencias.append("index weight_map differs from plan")
    for s in plano.shards:
        caminho = pasta / s.arquivo
        if not caminho.exists():
            divergencias.append(f"{s.arquivo} missing")
            continue
        registro = estado["shards"].get(s.arquivo, {})
        if registro.get("bytes") is not None and caminho.stat().st_size != registro["bytes"]:
            divergencias.append(f"{s.arquivo}: size {caminho.stat().st_size} differs from state {registro['bytes']}")
        cabecalho, base = _ler_cabecalho_local(caminho)
        if list(cabecalho) != [t.nome for t in s.tensores] and not s.intacto:
            divergencias.append(f"{s.arquivo}: header tensor order differs from plan")
        fim, posicoes = base, {}
        for t in s.tensores:
            d = cabecalho.get(t.nome)
            if d is None or d["dtype"] != t.dtype or tuple(d["shape"]) != t.forma:
                divergencias.append(f"{t.nome}: header {d} differs from plan {t.dtype} {t.forma}")
                continue
            fim = max(fim, base + d["data_offsets"][1])
            posicoes[t.nome] = base + d["data_offsets"][0]
        if caminho.stat().st_size != fim:
            divergencias.append(f"{s.arquivo}: file size {caminho.stat().st_size} differs from data end {fim}")
        if s.intacto:
            tarefas.append((caminho, 0, CorridaCopia(s.arquivo, 0, s.bytes_fonte, [])))
            continue
        for item in corridas_de_copia(s.tensores):
            primeiro = item.membros[0] if isinstance(item, CorridaCopia) else item
            if primeiro.nome in posicoes:
                tarefas.append((caminho, posicoes[primeiro.nome], item))

    def conferir_tensor(tarefa) -> list[str]:
        caminho, inicio, t = tarefa
        problemas: list[str] = []
        with open(caminho, "rb") as arquivo:
            def local(deslocamento: int, tamanho: int) -> bytes:
                arquivo.seek(inicio + deslocamento)
                return arquivo.read(tamanho)

            if isinstance(t, CorridaCopia):
                deslocamento = 0
                for dados in fonte.ler_em_blocos(t.arquivo, t.inicio, t.bytes, 64 * 1024**2):
                    if dados != local(deslocamento, len(dados)):
                        alvo_nome = t.arquivo if not t.membros else t.membros[0].nome
                        problemas.append(f"{alvo_nome}: copied bytes diverge from source at offset {deslocamento}")
                        break
                    deslocamento += len(dados)
            elif t.transformacao == "escala_ngram":
                if escala_u16 is None or local(0, 2) != struct.pack("<H", escala_u16):
                    problemas.append(f"{t.nome}: scale differs from state")
            elif t.transformacao == "fp8_ngram":
                largura = t.forma[1]
                linhas = max(1, min(t.forma[0], amostra // (2 * largura)))
                for primeira in sorted({0, (t.forma[0] - linhas) // 2, t.forma[0] - linhas}):
                    origem = fonte.ler(t.origem.arquivo, t.origem.inicio + primeira * 2 * largura, linhas * 2 * largura)
                    u16 = np.frombuffer(origem, dtype="<u2")
                    esperado = quantizar_fp8_por_tensor_bf16(u16, lut_fp8).tobytes()
                    if local(primeira * largura, linhas * largura) != esperado:
                        problemas.append(f"{t.nome}: FP8 diverges at rows {primeira}+{linhas}")
            else:
                origem = fonte.ler(t.origem.arquivo, t.origem.inicio, bytes_origem(t))
                u16 = np.frombuffer(origem, dtype="<u2").reshape(-1, t.origem.forma[1])
                peso, escala_mx = quantizar_mxfp4_bf16(u16)
                esperado = (peso if t.transformacao == "mxfp4_peso" else escala_mx).tobytes()
                gravado = local(0, t.bytes)
                if gravado != esperado:
                    problemas.append(f"{t.nome}: MXFP4 diverges from source quantization")
                if t.transformacao == "mxfp4_escala" and max(gravado) > E8M0_MAXIMO_KERNEL:
                    problemas.append(f"{t.nome}: E8M0 {max(gravado)} exceeds {E8M0_MAXIMO_KERNEL}")
        return problemas

    with concurrent.futures.ThreadPoolExecutor(max_workers=conexoes) as executor:
        for problemas in executor.map(conferir_tensor, tarefas):
            divergencias.extend(problemas)
    resumo = {
        "shards": len(plano.shards),
        "tensores": sum(len(s.tensores) for s in plano.shards),
        "conferencias_contra_a_fonte": len(tarefas),
        "divergencias": divergencias,
        "bytes_lidos_da_fonte": fonte.bytes_lidos,
    }
    (pasta / "conferencia-qwen4.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    if divergencias:
        raise RuntimeError(f"{len(divergencias)} mismatches; first: {divergencias[0]}")
    print(f"verify ok: {resumo['shards']} shards, {resumo['tensores']} tensors, "
          f"{len(tarefas)} source checks", flush=True)
    return resumo


def escrever_cabecalhos(fonte: Fonte, pasta: Path) -> dict:
    """Grava apenas os cabeçalhos safetensors da saída convertida, índice e `config.json`.

    @param fonte Fonte de leitura.
    @param pasta Pasta de saída.
    @return dict Resumo de shards, tensores e tamanhos esperados.
    @throws RuntimeError Se a pasta já contiver uma conversão real (para evitar truncar shards).
    @llmdoc Permite validar dimensões/leiaute em CPU sem baixar dezenas de GiB.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    with _trava_pasta(pasta):
        plano = planejar(fonte)
        cabecalhos = [(s, montar_cabecalho(s)) for s in plano.shards]
        conversao = [n for n in (NOME_ESTADO, NOME_RECIBO) if (pasta / n).exists()] + sorted(
            p.name for p in pasta.glob("*.parcial")
        )
        if conversao:
            raise RuntimeError(f"{pasta} already holds a conversion ({conversao}); refusing to overwrite shards")
        divergentes = [
            s.arquivo for s, c in cabecalhos
            if (pasta / s.arquivo).exists() and (pasta / s.arquivo).stat().st_size != len(c)
        ]
        if divergentes:
            raise RuntimeError(f"{pasta} has shards whose sizes differ from headers: {divergentes}")
        arquivo_total = 0
        for s, cabecalho in cabecalhos:
            (pasta / s.arquivo).write_bytes(cabecalho)
            arquivo_total += s.bytes_fonte if s.intacto else len(cabecalho) + s.bytes_dados
        gravar_indice(plano, pasta)
        (pasta / "config.json").write_bytes(fonte.ler_arquivo("config.json"))
        resumo = {
            "shards": len(plano.shards),
            "descartados_visual": len(plano.descartados),
            "bytes_descartados_visual": sum(t.bytes for t in plano.descartados),
            "tensores": sum(len(s.tensores) for s in plano.shards),
            "bytes_dados": sum(s.bytes_dados for s in plano.shards),
            "bytes_arquivos": arquivo_total,
            "bytes_fonte": sum(s.bytes_fonte for s in plano.shards),
            "shards_intactos": [s.arquivo for s in plano.shards if s.intacto],
        }
        (pasta / "resumo-cabecalhos.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
        return resumo


def main(argv: list[str] | None = None) -> int:
    """CLI independente do conversor (`convert`, `verify`, `headers`, `vision`).

    @param argv Argumentos opcionais (None = `sys.argv`).
    @return int 0 em sucesso.
    @llmdoc Também invocável diretamente fora de `napkin pull` para depuração, extração avulsa da torre visual ou fonte local.
    """
    analisador = argparse.ArgumentParser(
        prog="napkin-qwen4-converter",
        description="Streaming Qwen4-35B-A3B Quark converter (MXFP4 shared expert + FP8 n-gram LUT + BF16 vision tower, NumPy only).",
    )
    analisador.add_argument("command", choices=("convert", "verify", "headers", "vision"))
    analisador.add_argument("--source", default=FONTE_PADRAO, help="HF resolve URL or local folder")
    analisador.add_argument("--output", required=True, type=Path, help="output weights folder (or vision folder for 'vision')")
    analisador.add_argument("--vision-output", type=Path, default=None,
                            help="optional separate folder to also extract torre_visao.safetensors during 'convert'")
    analisador.add_argument("--min-free-gb", type=float, default=None)
    analisador.add_argument("--chunk-mib", type=int, default=64)
    analisador.add_argument("--connections", type=int, default=CONEXOES_PADRAO,
                            help="HTTP requests in flight across all shards")
    analisador.add_argument("--parallel", type=int, default=None, help="shards converted at the same time (convert only)")
    analisador.add_argument("--slice-rows", type=int)
    analisador.add_argument("--filter")
    analisador.add_argument("--sample-bytes", type=int, default=None)
    args = analisador.parse_args(argv)
    if args.filter and args.slice_rows is None:
        analisador.error("--filter requires --slice-rows")
    if args.vision_output is not None and args.command != "convert":
        analisador.error("--vision-output is only valid with 'convert' (use 'vision --output <dir>' instead)")
    if args.command == "vision":
        invalidas = [
            flag for flag, valor in (
                ("--slice-rows", args.slice_rows),
                ("--filter", args.filter),
                ("--parallel", args.parallel),
                ("--sample-bytes", args.sample_bytes),
            )
            if valor is not None
        ]
        if invalidas:
            analisador.error(f"'vision' does not accept {', '.join(invalidas)}")
    fonte = Fonte(args.source, conexoes=args.connections)
    if args.command == "convert":
        piso_gb = 6.0 if args.min_free_gb is None else args.min_free_gb
        converter(
            fonte, args.output,
            piso_livre=int(piso_gb * GIB),
            bloco=args.chunk_mib * 1024**2,
            fatia_linhas=args.slice_rows,
            filtro=args.filter,
            paralelo=SHARDS_EM_PARALELO if args.parallel is None else args.parallel,
            pasta_visao=args.vision_output,
        )
    elif args.command == "vision":
        piso_gb = 2.0 if args.min_free_gb is None else args.min_free_gb
        extrair_torre_visao(
            fonte,
            args.output,
            bloco=args.chunk_mib * 1024**2,
            piso_livre=int(piso_gb * GIB),
        )
    elif args.command == "verify":
        conferir(fonte, args.output, amostra=65536 if args.sample_bytes is None else args.sample_bytes)
    else:
        print(json.dumps(escrever_cabecalhos(fonte, args.output), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
