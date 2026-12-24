"""Extrator streaming da torre de visão Pixtral para Mistral 5 Nano, sem PyTorch.

Responsabilidades:
- Validar `params.json` e `consolidated.safetensors.index.json` (4 shards, 60.861 tensores) de
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` no Hugging Face;
- Conferir o contrato exato da torre visual Pixtral (prefixos `vision_encoder.`, `patch_merger.`,
  `pre_mm_projector_norm.` e `vision_language_adapter.`, 30 camadas ViT `dim=2048`, `patch=14`, `hidden=6144`,
  `out=3072`, `3.339.231.232 B` = `3,110 GiB` em BF16);
- Extrair em streaming (HTTP Range, sem baixar os 55,8 GiB de texto) a torre visual Pixtral para
  `torre_visao.safetensors` + recibo `torre_visao.json` com gravação atômica (`.parcial` + `fsync` + `os.replace`),
  trava exclusiva de pasta e cancelamento limpo em caso de erro.

@package napkin.converters.conversor_mistral5
@llmdoc Roda em Python 3.12 puro (zero PyTorch e zero NumPy). Chamado pela instalação do pacote
        (`napkin.pacote`). Mensagens para a pessoa em inglês; identificadores e `@llmdoc` em português.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

REPOSITORIO_MISTRAL5 = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
"""Repositório oficial no Hugging Face do Mistral 5 Nano, gravado nos metadados do shard de visão."""

CONEXOES = 8
"""Leituras HTTP Range simultâneas."""

VERSAO_EXTRATOR_VISAO = "mistral5-nano-pixtral/v1"
"""Identidade da receita de extração da torre visual Pixtral."""

PREFIXOS_VISAO_PIXTRAL = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
"""Prefixos dos tensores da torre visual Pixtral no checkpoint consolidado."""

DIMENSOES_PIXTRAL_FIXAS: dict[str, int] = {
    "hidden_size": 2048,
    "num_channels": 3,
    "patch_size": 14,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "spatial_merge_size": 2,
}
"""Constantes fixas de `vision_encoder` em `params.json` exigidas pelos kernels `torre_visao_pixtral_device.h`."""

TENSORES_CHECKPOINT_ESPERADOS = 60861
"""Total exato de tensores no `consolidated.safetensors.index.json` oficial."""

TENSORES_VISAO_PIXTRAL_ESPERADOS = 276
"""Total exato de tensores BF16 da torre visual Pixtral (`2 + 30*9 + 4 = 276`)."""

BYTES_VISAO_PIXTRAL_ESPERADOS = 3339231232
"""Soma exata de bytes BF16 da torre visual Pixtral (`3,110 GiB`)."""

NOME_SHARD_VISAO = "torre_visao.safetensors"
NOME_RECIBO_VISAO = "torre_visao.json"
NOME_TRAVA_VISAO = "conversor-mistral5.lock"
LIMITE_CABECALHO = 64 * 1024**2
GIB = 1024**3
PISO_DISCO_LIVRE_BYTES = 2 * GIB


class _RedirecionadorSemAuth(urllib.request.HTTPRedirectHandler):
    """Remove o cabeçalho `Authorization` quando um redirecionamento HTTP troca de host/esquema/porta.

    @llmdoc Evita vazamento de `HF_TOKEN` para CDNs assinados e erros HTTP 400 por autenticação dupla.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Cria o pedido redirecionado preservando credenciais apenas na mesma origem.

        @param req requisição original.
        @param fp corpo da resposta 3xx.
        @param code código HTTP.
        @param msg razão HTTP.
        @param headers cabeçalhos da resposta.
        @param newurl destino do redirecionamento.
        @return urllib.request.Request | None nova requisição.
        @llmdoc Sobrescreve contrato padrão de `urllib.request.HTTPRedirectHandler`.
        """
        novo = super().redirect_request(req, fp, code, msg, headers, newurl)
        if novo is None:
            return None
        orig = urlsplit(req.full_url)
        dest = urlsplit(novo.full_url)
        if (orig.scheme, orig.netloc) != (dest.scheme, dest.netloc):
            novo.remove_header("Authorization")
            novo.unredirected_hdrs.pop("Authorization", None)
        return novo


@dataclass(frozen=True)
class TensorOrigemMistral5:
    """Metadados exatos de um tensor num shard `.safetensors` do Mistral 5 Nano.

    @llmdoc Guarda deslocamento absoluto no arquivo do shard (`inicio_arquivo`) já somado a `8 + tam_cabecalho`.
    """

    nome: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    inicio_arquivo: int
    tamanho_bytes: int


@dataclass(frozen=True)
class PlanoVisaoPixtral:
    """Plano completo validado para extrair `torre_visao.safetensors` do Mistral 5 Nano.

    @llmdoc Contém os tensores ordenados lexicograficamente, o cabeçalho JSON pré-calculado e o tamanho final do
            arquivo safetensors de saída.
    """

    tensores: tuple[TensorOrigemMistral5, ...]
    bytes_dados: int
    cabecalho_bytes: bytes
    tamanho_arquivo_final: int


def eh_tensor_visao_pixtral(nome: str) -> bool:
    """Indica se um nome de tensor pertence à torre visual Pixtral.

    @param nome chave exata do tensor no índice safetensors.
    @return bool verdadeiro para os 4 prefixos da torre visual.
    @llmdoc Espelha `classificar_tensor_mistral5` em `leiaute_pesos_mistral5.h`.
    """
    return nome.startswith(PREFIXOS_VISAO_PIXTRAL)


def validar_params_mistral5(params: dict) -> None:
    """Confere `params.json` do Mistral 5 Nano contra as constantes compiladas do motor e da torre Pixtral.

    @param params conteúdo decodificado de `params.json`.
    @return None
    @throws ValueError se qualquer dimensão obrigatória divergir do contrato compilado.
    @llmdoc Garante falha ruidosa antes de qualquer download ou alocação caso um checkpoint incompatível seja apontado.
    """
    esperados_texto = {
        "dim": 3072,
        "n_layers": 72,
        "vocab_size": 262144,
        "head_dim": 256,
        "n_heads": 16,
        "n_kv_heads": 1,
        "hidden_dim": 12288,
    }
    for chave, valor_esp in esperados_texto.items():
        if int(params.get(chave, -1)) != valor_esp:
            raise ValueError(f"params.json: expected {chave}={valor_esp}, got {params.get(chave)!r}")

    visao = params.get("vision_encoder")
    if not isinstance(visao, dict):
        raise ValueError("params.json: missing 'vision_encoder' section")
    for chave, valor_esp in DIMENSOES_PIXTRAL_FIXAS.items():
        if int(visao.get(chave, -1)) != valor_esp:
            raise ValueError(f"params.json vision_encoder: expected {chave}={valor_esp}, got {visao.get(chave)!r}")


def validar_indice_mistral5(indice: dict) -> None:
    """Confere `consolidated.safetensors.index.json` quanto ao total de tensores e aos tensores de visão.

    @param indice conteúdo decodificado de `consolidated.safetensors.index.json`.
    @return None
    @throws ValueError se `weight_map` faltar ou divergir das contagens canônicas.
    @llmdoc Validação instantânea em CPU (<50 ms) sem precisar baixar nenhum peso.
    """
    mapa = indice.get("weight_map")
    if not isinstance(mapa, dict) or not mapa:
        raise ValueError("consolidated.safetensors.index.json: missing or empty 'weight_map'")

    total = len(mapa)
    if total != TENSORES_CHECKPOINT_ESPERADOS:
        raise ValueError(
            f"consolidated.safetensors.index.json: expected {TENSORES_CHECKPOINT_ESPERADOS} tensors, got {total}"
        )
    visao = sum(1 for nome in mapa if eh_tensor_visao_pixtral(nome))
    if visao != TENSORES_VISAO_PIXTRAL_ESPERADOS:
        raise ValueError(
            f"consolidated.safetensors.index.json: expected {TENSORES_VISAO_PIXTRAL_ESPERADOS} Pixtral vision "
            f"tensors, got {visao}"
        )


class FonteMistral5:
    """Leitura por faixa de bytes (HTTP Range) de uma revisão no Hugging Face, com cancelamento seguro.

    @llmdoc Permite validar e extrair os 3,11 GiB da torre Pixtral sem baixar os 55,8 GiB restantes do checkpoint.
    """

    def __init__(self, repositorio: str, revisao: str) -> None:
        """Abre a fonte HTTP.

        @param repositorio repositório do Hugging Face.
        @param revisao commit do repositório.
        @return None
        @llmdoc Lê `HF_TOKEN` do ambiente apenas para requisições ao host original (nunca em redirecionamentos CDN). O
                semáforo limita a CONEXOES as requisições simultâneas.
        """
        self.base = f"https://huggingface.co/{repositorio}/resolve/{revisao}"
        self._sem_http = threading.Semaphore(CONEXOES)
        self._token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        self._opener = urllib.request.build_opener(_RedirecionadorSemAuth())

    def ler_tudo(self, arquivo: str, cancelar: threading.Event | None = None) -> bytes:
        """Lê integralmente um arquivo pequeno (`params.json`, índice, etc.).

        @param arquivo nome relativo do arquivo no checkpoint.
        @param cancelar evento opcional para interromper retentativas.
        @return bytes conteúdo completo do arquivo.
        @throws RuntimeError em erro de leitura ou cancelamento.
        @llmdoc Para arquivos grandes (shards), use sempre `ler_faixa`.
        """
        return self._requisitar_http(f"{self.base}/{arquivo}", None, None, cancelar)

    def ler_faixa(self, arquivo: str, inicio: int, tamanho: int,
                  cancelar: threading.Event | None = None) -> bytes:
        """Lê exatamente `tamanho` bytes a partir de `inicio` no arquivo indicado.

        @param arquivo nome relativo do shard `.safetensors`.
        @param inicio deslocamento inicial em bytes (`>= 0`).
        @param tamanho quantidade exata de bytes (`> 0`).
        @param cancelar evento opcional de cancelamento imediato.
        @return bytes bloco lido com comprimento exato `tamanho`.
        @throws RuntimeError se o arquivo for curto demais, se o HTTP falhar após retentativas ou se cancelado.
        @llmdoc Usa o cabeçalho `Range: bytes=inicio-(inicio+tamanho-1)` e valida status 206 + tamanho exato.
        """
        if inicio < 0 or tamanho <= 0:
            raise ValueError(f"invalid byte range: inicio={inicio}, tamanho={tamanho}")
        return self._requisitar_http(f"{self.base}/{arquivo}", inicio, tamanho, cancelar)

    def _requisitar_http(self, url: str, inicio: int | None, tamanho: int | None,
                         cancelar: threading.Event | None) -> bytes:
        """Executa GET (inteiro ou HTTP Range) com até 5 retentativas e backoff cancelável.

        @param url URL absoluta do arquivo.
        @param inicio início da faixa ou `None` para GET completo.
        @param tamanho tamanho esperado da faixa ou `None`.
        @param cancelar evento opcional de cancelamento.
        @return bytes corpo recebido.
        @throws RuntimeError se esgotar tentativas ou for cancelado.
        @llmdoc Lê o corpo em blocos de 1 MiB checando `cancelar.is_set()` para abortar imediatamente sem reter RAM.
        """
        ultimo_erro: Exception | None = None
        for tentativa in range(5):
            if cancelar is not None and cancelar.is_set():
                raise RuntimeError("cancelled")
            req = urllib.request.Request(url, method="GET")
            if self._token:
                req.add_header("Authorization", f"Bearer {self._token}")
            if inicio is not None and tamanho is not None:
                req.add_header("Range", f"bytes={inicio}-{inicio + tamanho - 1}")
            try:
                with self._sem_http:
                    if cancelar is not None and cancelar.is_set():
                        raise RuntimeError("cancelled")
                    with self._opener.open(req, timeout=60) as resp:
                        if inicio is not None and resp.status != 206:
                            raise RuntimeError(f"HTTP {resp.status} for Range request on {url}")
                        partes: list[bytes] = []
                        lidos = 0
                        while True:
                            if cancelar is not None and cancelar.is_set():
                                raise RuntimeError("cancelled")
                            bloco = resp.read(1024 * 1024)
                            if not bloco:
                                break
                            partes.append(bloco)
                            lidos += len(bloco)
                        dados = b"".join(partes)
                        if tamanho is not None and lidos != tamanho:
                            raise RuntimeError(f"short HTTP Range read on {url}: got {lidos}, expected {tamanho}")
                        return dados
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, RuntimeError) as erro:
                if str(erro) == "cancelled":
                    raise
                if isinstance(erro, urllib.error.HTTPError) and erro.code in (401, 403, 404):
                    raise
                ultimo_erro = erro
                espera = min(16.0, 0.5 * (2 ** tentativa))
                if cancelar is not None:
                    if cancelar.wait(espera):
                        raise RuntimeError("cancelled") from None
                else:
                    time.sleep(espera)
        raise RuntimeError(f"HTTP fetch failed after 5 attempts ({url}): {ultimo_erro}")


def ler_cabecalho_safetensors(fonte: FonteMistral5, shard: str) -> tuple[int, dict]:
    """Lê apenas o cabeçalho JSON de um shard `.safetensors` (8 bytes + JSON).

    @param fonte fonte HTTP Range.
    @param shard nome do arquivo shard.
    @return tuple[int, dict] `(offset_inicio_dados, dicionario_cabecalho)`.
    @throws ValueError se o tamanho do cabeçalho for inválido ou o JSON não for um objeto.
    @llmdoc Consome apenas poucos megabytes por shard mesmo em checkpoints de 60 GiB.
    """
    tam_cab = struct.unpack("<Q", fonte.ler_faixa(shard, 0, 8))[0]
    if tam_cab == 0 or tam_cab > LIMITE_CABECALHO:
        raise ValueError(f"{shard}: invalid safetensors header size {tam_cab}")
    cab = json.loads(fonte.ler_faixa(shard, 8, tam_cab).decode("utf-8"))
    if not isinstance(cab, dict):
        raise ValueError(f"{shard}: safetensors header is not a JSON object")
    return 8 + tam_cab, cab


def planejar_torre_visao_pixtral(fonte: FonteMistral5) -> PlanoVisaoPixtral:
    """Valida `params.json` + índice + cabeçalhos dos shards e monta o plano exato de `torre_visao.safetensors`.

    @param fonte fonte HTTP Range do checkpoint Mistral 5 Nano.
    @return PlanoVisaoPixtral plano validado com os 276 tensores BF16 (`3.339.231.232 B`).
    @throws ValueError se dimensões, contagem de tensores, dtype BF16 ou soma de bytes divergirem.
    @llmdoc Lê somente os cabeçalhos dos shards que efetivamente contêm tensores da torre visual Pixtral.
    """
    params = json.loads(fonte.ler_tudo("params.json").decode("utf-8"))
    validar_params_mistral5(params)
    indice = json.loads(fonte.ler_tudo("consolidated.safetensors.index.json").decode("utf-8"))
    validar_indice_mistral5(indice)

    mapa: dict[str, str] = indice["weight_map"]
    shards_visao = sorted({shard for nome, shard in mapa.items() if eh_tensor_visao_pixtral(nome)})

    encontrados: list[TensorOrigemMistral5] = []
    nomes_vistos: set[str] = set()
    for shard in shards_visao:
        base_dados, cab = ler_cabecalho_safetensors(fonte, shard)
        faixas_shard: list[tuple[int, int, str]] = []
        for nome, meta in cab.items():
            if nome == "__metadata__" or not eh_tensor_visao_pixtral(nome):
                continue
            if nome in nomes_vistos:
                raise ValueError(f"Pixtral vision tensor duplicated across shards: {nome!r}")
            nomes_vistos.add(nome)
            dtype = str(meta["dtype"])
            if dtype != "BF16":
                raise ValueError(f"Pixtral vision tensor {nome!r} expected BF16, got {dtype!r}")
            shape = tuple(int(x) for x in meta["shape"])
            if not shape or any(d <= 0 for d in shape):
                raise ValueError(f"Pixtral vision tensor {nome!r} has invalid shape {shape}")
            ini, fim = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            tam = fim - ini
            esperado_tam = math.prod(shape) * 2  # BF16 = 2 bytes/elemento
            if ini < 0 or fim <= ini or tam != esperado_tam:
                raise ValueError(
                    f"Pixtral vision tensor {nome!r} has inconsistent data_offsets [{ini}, {fim}] for BF16 shape {shape}"
                )
            faixas_shard.append((ini, fim, nome))
            encontrados.append(
                TensorOrigemMistral5(
                    nome=nome,
                    shard=shard,
                    dtype=dtype,
                    shape=shape,
                    inicio_arquivo=base_dados + ini,
                    tamanho_bytes=tam,
                )
            )
        faixas_shard.sort(key=lambda x: x[0])
        for idx_f in range(1, len(faixas_shard)):
            if faixas_shard[idx_f][0] < faixas_shard[idx_f - 1][1]:
                raise ValueError(
                    f"{shard}: overlapping data_offsets between {faixas_shard[idx_f - 1][2]!r} and {faixas_shard[idx_f][2]!r}"
                )

    encontrados.sort(key=lambda t: t.nome)
    if len(encontrados) != TENSORES_VISAO_PIXTRAL_ESPERADOS:
        raise ValueError(
            f"Pixtral vision plan: expected {TENSORES_VISAO_PIXTRAL_ESPERADOS} tensors, got {len(encontrados)}"
        )

    cab_saida: dict[str, object] = {
        "__metadata__": {
            "source_repo": REPOSITORIO_MISTRAL5,
            "extractor_version": VERSAO_EXTRATOR_VISAO,
            "vision_architecture": "pixtral_30l_2048_patch14",
        }
    }
    cursor = 0
    for t in encontrados:
        cab_saida[t.nome] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [cursor, cursor + t.tamanho_bytes],
        }
        cursor += t.tamanho_bytes

    if cursor != BYTES_VISAO_PIXTRAL_ESPERADOS:
        raise ValueError(
            f"Pixtral vision plan: expected {BYTES_VISAO_PIXTRAL_ESPERADOS} data bytes, got {cursor}"
        )

    cab_bytes = json.dumps(cab_saida, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(cab_bytes)) % 8
    if pad:
        cab_bytes += b" " * pad
    tamanho_final = 8 + len(cab_bytes) + cursor
    return PlanoVisaoPixtral(
        tensores=tuple(encontrados),
        bytes_dados=cursor,
        cabecalho_bytes=cab_bytes,
        tamanho_arquivo_final=tamanho_final,
    )


@contextmanager
def _trava_pasta(pasta: Path):
    """Adquire trava exclusiva não-bloqueante na pasta de saída (`fcntl.flock` no POSIX, `msvcrt` no Windows).

    @param pasta diretório onde `torre_visao.safetensors` será gravado.
    @return Iterator[None] contexto com a trava ativa.
    @throws RuntimeError se outra instância já estiver extraindo na mesma pasta.
    @llmdoc Impede corrupção por duas extrações concorrentes na mesma pasta.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_trava = pasta / NOME_TRAVA_VISAO
    arq = open(caminho_trava, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(arq.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as erro:
                raise RuntimeError(f"another extraction holds lock on {pasta}") from erro
        else:
            import fcntl
            try:
                fcntl.flock(arq.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as erro:
                raise RuntimeError(f"another extraction holds lock on {pasta}") from erro
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                arq.seek(0)
                msvcrt.locking(arq.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(arq.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        arq.close()


def extrair_torre_visao_mistral5(
    destino: Path,
    *,
    repositorio: str,
    revisao: str,
) -> Path:
    """Extrai em streaming os 276 tensores BF16 (`3,110 GiB`) da torre Pixtral para `destino/torre_visao.safetensors`.

    @param destino pasta de saída onde `torre_visao.safetensors` e `torre_visao.json` serão gravados.
    @param repositorio id do repositório no Hugging Face.
    @param revisao commit do repositório.
    @return Path caminho final de `torre_visao.safetensors`.
    @throws RuntimeError em falta de disco, erro de leitura ou verificação final inconsistente.
    @llmdoc Grava atomicamente em `.parcial`, chama `flush` + `os.fsync`, verifica tamanho exato e promove com
            `os.replace`, limpando `.parcial` e cancelando todos os workers em qualquer exceção.
    """
    pasta = Path(destino)
    fonte = FonteMistral5(repositorio, revisao)
    plano = planejar_torre_visao_pixtral(fonte)

    with _trava_pasta(pasta):
        parcial = pasta / f"{NOME_SHARD_VISAO}.parcial"
        final = pasta / NOME_SHARD_VISAO
        parcial.unlink(missing_ok=True)

        livre = shutil.disk_usage(pasta).free
        if livre - plano.tamanho_arquivo_final < PISO_DISCO_LIVRE_BYTES:
            raise RuntimeError(
                f"insufficient free disk space in {pasta}: free={livre / GIB:.2f} GiB, "
                f"needed={(plano.tamanho_arquivo_final + PISO_DISCO_LIVRE_BYTES) / GIB:.2f} GiB"
            )

        cancelar = threading.Event()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=CONEXOES)
        sucesso = False
        try:
            fila: collections.deque[concurrent.futures.Future[bytes]] = collections.deque()
            prox_idx = 0
            total_t = len(plano.tensores)

            def encher_janela() -> None:
                nonlocal prox_idx
                while prox_idx < total_t and len(fila) < CONEXOES:
                    t = plano.tensores[prox_idx]
                    fila.append(executor.submit(fonte.ler_faixa, t.shard, t.inicio_arquivo, t.tamanho_bytes, cancelar))
                    prox_idx += 1

            hash_arquivo = hashlib.sha256()
            encher_janela()
            with open(parcial, "wb") as out:
                pref = struct.pack("<Q", len(plano.cabecalho_bytes))
                out.write(pref)
                out.write(plano.cabecalho_bytes)
                hash_arquivo.update(pref)
                hash_arquivo.update(plano.cabecalho_bytes)
                while fila:
                    bloco = fila.popleft().result()
                    out.write(bloco)
                    hash_arquivo.update(bloco)
                    del bloco
                    encher_janela()
                out.flush()
                os.fsync(out.fileno())

            if parcial.stat().st_size != plano.tamanho_arquivo_final:
                raise RuntimeError(
                    f"{parcial}: size mismatch ({parcial.stat().st_size} != {plano.tamanho_arquivo_final})"
                )
            os.replace(parcial, final)

            recibo = {
                "version": VERSAO_EXTRATOR_VISAO,
                "source": fonte.base,
                "revision": revisao,
                "tensors": len(plano.tensores),
                "data_bytes": plano.bytes_dados,
                "file_bytes": plano.tamanho_arquivo_final,
                "sha256": hash_arquivo.hexdigest(),
            }
            recibo_tmp = pasta / f"{NOME_RECIBO_VISAO}.parcial"
            recibo_tmp.write_text(json.dumps(recibo, indent=2) + "\n", encoding="utf-8")
            os.replace(recibo_tmp, pasta / NOME_RECIBO_VISAO)
            sucesso = True
            return final
        except BaseException:
            cancelar.set()
            parcial.unlink(missing_ok=True)
            raise
        finally:
            executor.shutdown(wait=sucesso, cancel_futures=not sucesso)
