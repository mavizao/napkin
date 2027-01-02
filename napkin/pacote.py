"""Pacote do motor de um modelo: molde versionado, instalação conferida em `kernels\\<id>` e configuração do `serve`.

Responsabilidades:
- ler o molde versionado `models/engines/<id>.json`: o argv do motor sem caminhos (com marcadores), os contextos
  oferecidos (`programas`, com as linhas quentes do Engram e o fator YaRN de cada um), as opções por número de vagas,
  a memória medida de cada combinação, as opções do lote, a torre de visão, os metadados da NPU a reescrever e a
  lista dos artefatos com tamanho e SHA-256;
- montar as combinações (vagas, contexto) do molde e escolher a pedida (ou a de maior contexto) recusando, com o
  motivo, a que não existe, não foi medida ou não cabe na memória livre da GPU e da RAM desta máquina;
- instalar o pacote (`napkin package`): copiar os artefatos de uma pasta de origem para `kernels\\<id>`, conferindo o
  SHA-256 de cada um contra o molde, reescrever nos `.e3` da NPU os caminhos absolutos do `.xclbin` e das instruções
  para a pasta instalada e instalar a torre de visão (extraindo dos pesos locais em checkpoints completos como o
  Flash-Next, ou copiando de `weights\\<id>\\vision` / baixando em streaming via `conversor_qwen4.py` em modelos
  com conversor streaming como o Qwen4-35B-A3B);
- regravar a lista de artefatos do molde a partir de uma pasta de origem (`--record`, para quem gera o pacote);
- conferir um pacote instalado e montar, a partir do registro do residente, os manifestos e a configuração do motor
  real que o `napkin serve --model` passa ao servidor.

@package napkin.pacote
@llmdoc Marcadores do argv do molde: `{pacote}` (pasta `kernels\\<id>`), `{contexto}`, `{quente_linhas}` (o máximo de
        linhas do Engram na memória da GPU naquele contexto; o motor usa menos quando a memória livre não chega),
        `{gdn_mxfp4}` (o modo do residente vivo) e `{visao}` (a torre de visão); marcador desconhecido ou que sobra
        falha. A memória de cada combinação
        (`memoria["<N>x<T>"]`, em GiB) é o quanto o motor tomou da GPU (memória livre no início do motor menos a
        mínima durante a troca) e da RAM do processo do residente, medida na GPU; a escolha exige essa memória livre mais MARGEM_MEMORIA_GIB, com a livre da GPU lida
        do registro (o residente logo depois de pronto) e a da RAM lida do Windows na hora. Só as combinações medidas
        são oferecidas (`combinacoes_medidas`): a que não coube na máquina de medição fica fora de `memoria`. Uma
        abertura que falha por falta de memória e sai limpa (`CODIGO_ERRO_HOST_LIMPO`) não contamina o residente, e o
        pedido seguinte tenta de novo; sem a saída limpa, ele só sai pelo `napkin resident --stop`. O argv
        final começa pela biblioteca do motor (o residente troca o argv[0] pela DLL/SO) seguida de `pesos=` com o
        texto exato do `contrato_carga` do registro (sem HSACO externo). Os `.e3` são conferidos pelo SHA-256 da forma
        distribuída e só
        depois reescritos (o leitor `carregar_artefato_E3` lê os caminhos com `std::quoted` e abre como estão, por isso
        o caminho vai absoluto e com a barra invertida escapada). O perfil de N vagas usa sempre o lote (`perfis_vagas`
        com a chave N): com Delta-E8M0 o residente só aceita motor de lote (`residente_pesos.hip`, serve_lote).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.error
from pathlib import Path

from .plataforma import nomes_artefatos_build, normalizar_caminho_molde
from .variantes import id_motor

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "models" / "catalog.json"
PASTA_MOLDES = RAIZ / "models" / "engines"
NOME_RECIBO = "package-receipt.json"
NOME_DLL_MOTOR, _ = nomes_artefatos_build()
SUBPASTA_VISAO_PESOS = "vision"
NOME_SHARD_VISAO = "torre_visao.safetensors"
NOME_RECIBO_VISAO = "torre_visao.json"
PREFIXO_VISUAL = "model.visual."
TENSORES_TORRE_VISAO_ESPERADOS = 333
PREFIXOS_VISUAIS_PIXTRAL = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
TENSORES_TORRE_VISAO_PIXTRAL = 276
PREFIXOS_VISUAIS_VITG14 = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)
TENSORES_TORRE_VISAO_VITG14_ACEITOS = (809, 1309)
BYTES_POR_ELEMENTO_SAFETENSORS = {"BF16": 2, "F16": 2, "I8": 1, "U8": 1}
PEDACO_COPIA = 16 << 20
OCIOSO_PADRAO_S = 900.0
INTERVALO_CESSAO_PADRAO_S = 5.0
MARGEM_MEMORIA_GIB = 1.0
GIB = 1 << 30
LINHA_CAMINHO_E3 = re.compile(r'^(xclbin|instrucoes|IR_HOST) "((?:[^"\\]|\\.)*)"(.*)$')


def _caminho_relativo(base: Path, relativo: str) -> Path:
    """Resolve um caminho relativo do molde (`\\` ou `/`) sob `base`, recusando saída da pasta.

    @param base Pasta raiz (`kernels\\<id>`).
    @param relativo Caminho relativo declarado no molde.
    @return Path Caminho resolvido sob `base`.
    @throws SystemExit Caminho vazio, absoluto ou com `.`/`..`.
    @llmdoc Mantém os moldes portáveis entre Windows e Linux (testes) e impede path traversal.
    """
    if not isinstance(relativo, str) or not relativo or relativo.startswith(("/", "\\")) or ":" in relativo:
        raise SystemExit(f"invalid relative path in template: {relativo!r}")
    partes = [p for p in relativo.replace("\\", "/").split("/") if p]
    if not partes or any(p in (".", "..") for p in partes):
        raise SystemExit(f"invalid relative path in template: {relativo!r}")
    return base.joinpath(*partes)


def validar_shard_visao(caminho: Path, *, formato: str = "qwen") -> tuple[bool, str]:
    """Valida o cabeçalho e o tamanho exato de um shard da torre de visão em modo somente-leitura.

    @param caminho Caminho do arquivo `.safetensors` da torre de visão.
    @param formato `"qwen"` (`333` tensores `model.visual.*` BF16), `"pixtral"` (`276` tensores Pixtral BF16) ou
           `"vit_g14"` (`1.309` tensores visuais do shard `model-00004-of-00004.safetensors` do checkpoint oficial
           `Muse-Glimmer-1.5-30B-INT4` ou `809` tensores BF16 de `torre_visao.safetensors`).
    @return tuple[bool, str] `(True, "")` quando válido; `(False, motivo)` quando ausente, truncado ou inválido.
    @llmdoc Lê apenas o prefixo de cabeçalho safetensors (< 1 ms, sem NumPy/PyTorch), exigindo os tensores
            esperados empacotados de forma contígua e batendo com o tamanho real do arquivo.
    """
    if formato not in ("qwen", "pixtral", "vit_g14"):
        return False, f"unknown vision tower format {formato!r}"
    if not caminho.is_file():
        return False, "file not found"
    try:
        tamanho_arquivo = caminho.stat().st_size
        if tamanho_arquivo < 8:
            return False, "file smaller than 8-byte safetensors header"
        with open(caminho, "rb") as arquivo:
            tam_cab = struct.unpack("<Q", arquivo.read(8))[0]
            if tam_cab == 0 or tam_cab > 64 * 1024 * 1024 or 8 + tam_cab > tamanho_arquivo:
                return False, f"invalid safetensors header size ({tam_cab})"
            cabecalho = json.loads(arquivo.read(tam_cab))
    except (OSError, ValueError, TypeError, struct.error) as erro:
        return False, f"unreadable safetensors header: {erro}"
    if not isinstance(cabecalho, dict):
        return False, "safetensors header is not a JSON object"
    tensores = [(nome, entrada) for nome, entrada in cabecalho.items() if nome != "__metadata__"]
    if formato == "vit_g14":
        if len(tensores) not in TENSORES_TORRE_VISAO_VITG14_ACEITOS:
            return False, f"expected 1309 (or 809) ViT-G/14 vision tensors, found {len(tensores)}"
    else:
        esperados = TENSORES_TORRE_VISAO_PIXTRAL if formato == "pixtral" else TENSORES_TORRE_VISAO_ESPERADOS
        if len(tensores) != esperados:
            return False, f"expected {esperados} vision tensors, found {len(tensores)}"
    intervalos: list[tuple[int, int]] = []
    for nome, entrada in tensores:
        if formato == "vit_g14":
            prefixo_ok = isinstance(nome, str) and nome.startswith(PREFIXOS_VISUAIS_VITG14)
        elif formato == "pixtral":
            prefixo_ok = isinstance(nome, str) and nome.startswith(PREFIXOS_VISUAIS_PIXTRAL)
        else:
            prefixo_ok = isinstance(nome, str) and nome.startswith(PREFIXO_VISUAL)
        if not prefixo_ok:
            return False, f"unexpected non-visual tensor {nome!r}"
        if not isinstance(entrada, dict):
            return False, f"{nome}: invalid tensor descriptor"
        dtype = entrada.get("dtype")
        if formato == "vit_g14":
            if dtype not in BYTES_POR_ELEMENTO_SAFETENSORS:
                return False, f"{nome}: unsupported ViT-G/14 dtype {dtype!r}"
            bytes_elem = BYTES_POR_ELEMENTO_SAFETENSORS[dtype]
        else:
            if dtype != "BF16":
                return False, f"{nome}: expected BF16 dtype"
            bytes_elem = 2
        forma = entrada.get("shape")
        if not isinstance(forma, list) or not forma or any(
            not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in forma
        ):
            return False, f"{nome}: invalid shape {forma!r}"
        offsets = entrada.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in offsets
        ):
            return False, f"{nome}: invalid data_offsets {offsets!r}"
        ini, fim = offsets
        esperado = bytes_elem * math.prod(forma)
        if fim - ini != esperado:
            return False, f"{nome}: byte span {fim - ini} does not match {dtype} shape {forma} ({esperado})"
        intervalos.append((ini, fim))
    intervalos.sort()
    cursor = 0
    for ini, fim in intervalos:
        if ini != cursor:
            return False, f"non-contiguous data_offsets at byte {ini} (expected {cursor})"
        cursor = fim
    if tamanho_arquivo != 8 + tam_cab + cursor:
        return False, f"file size {tamanho_arquivo} does not match header + tensor bytes {8 + tam_cab + cursor}"
    return True, ""


def _copiar_arquivo_atomico(origem: Path, destino: Path) -> None:
    """Copia um arquivo local de forma atômica (`.parcial` + `fsync` + `os.replace`).

    @param origem Arquivo de origem existente.
    @param destino Caminho final.
    @return None
    @throws OSError Falha de leitura/escrita; remove `.parcial` em qualquer exceção.
    @llmdoc Garante que um arquivo parcial nunca fique no caminho final.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    esperado = origem.stat().st_size
    try:
        with open(origem, "rb") as entrada, open(parcial, "wb") as saida:
            while bloco := entrada.read(PEDACO_COPIA):
                saida.write(bloco)
            saida.flush()
            os.fsync(saida.fileno())
        if parcial.stat().st_size != esperado:
            raise OSError(f"{destino}: copied {parcial.stat().st_size} bytes, expected {esperado}")
        os.replace(parcial, destino)
    except BaseException:
        parcial.unlink(missing_ok=True)
        raise


def _modelo_do_catalogo(modelo_id: str) -> dict | None:
    """Busca a entrada de `modelo_id` em `models/catalog.json`.

    @param modelo_id Id do modelo no catálogo.
    @return dict | None Entrada do catálogo, ou None se o catálogo não listar esse id.
    @llmdoc Usado quando `instalar_pacote` é chamado sem `modelo` explícito.
    """
    if not CATALOGO.is_file():
        return None
    dados = json.loads(CATALOGO.read_text(encoding="utf-8"))
    modelos = dados.get("modelos")
    if not isinstance(modelos, list):
        return None
    return next((m for m in modelos if isinstance(m, dict) and m.get("id") == modelo_id), None)


def _garantir_torre_visao(modelo_id: str, visao: Path, pasta_pesos: Path, modelo: dict | None = None,
                          formato_visao: str = "qwen") -> None:
    """Garante `torre_visao.safetensors` válido em `visao` para o pacote instalado.

    @param modelo_id Id do modelo no catálogo.
    @param visao Caminho final esperado (`kernels\\<id>\\vision\\torre_visao.safetensors`).
    @param pasta_pesos Pasta de pesos do modelo (`weights\\<id>`).
    @param modelo Entrada do catálogo (opcional; lida de `models/catalog.json` quando omitida).
    @param formato_visao `"qwen"` (padrão) ou `"pixtral"` (Mistral 5 Nano).
    @return None
    @throws SystemExit Nome de arquivo inesperado, conversor desconhecido, shard local corrompido, pesos locais
            ausentes (checkpoint completo), dependência `numpy` ausente ou falha de rede/disco na extração streaming.
    @llmdoc Se `visao` já existe e passa em `validar_shard_visao`, não refaz nada. Em modelos `pixtral`/`nemochonk`,
            reutiliza `weights\\<id>\\vision\\torre_visao.safetensors` ou extrai via `conversor_mistral5`, dos shards de
            `weights\\<id>` quando estão lá e do Hugging Face quando não. Em modelos
            com `converter` streaming (`qwen4_mxfp4_plefp8`), reutiliza `weights\\<id>\\vision\\torre_visao.safetensors`
            ou extrai via `conversor_qwen4`. Em checkpoints completos sem `converter` (ex.: Flash-Next), extrai dos
            shards locais via `conversor_torre_visao`.
    """
    if visao.name != NOME_SHARD_VISAO:
        raise SystemExit(f"vision path {visao} must end with {NOME_SHARD_VISAO}")
    if modelo is None:
        modelo = _modelo_do_catalogo(modelo_id)
    if isinstance(modelo, dict) and modelo.get("model_type") == "nemochonk":
        formato_visao = "pixtral"
    elif isinstance(modelo, dict) and modelo.get("model_type") == "muse_glimmer":
        formato_visao = "vit_g14"
    visao_invalida = False
    if visao.is_file():
        ok, _ = validar_shard_visao(visao, formato=formato_visao)
        if ok:
            return
        visao_invalida = True
    if formato_visao == "vit_g14":
        shard_ckpt = _shard_visao_vitg14_no_checkpoint(pasta_pesos)
        if shard_ckpt is not None:
            ok, motivo = validar_shard_visao(shard_ckpt, formato="vit_g14")
            if not ok:
                raise SystemExit(
                    f"ViT-G/14 vision shard {shard_ckpt} is invalid ({motivo}); "
                    f"run 'napkin pull {modelo_id}' again to repair the checkpoint"
                )
            if visao_invalida:
                try:
                    visao.unlink()
                except OSError as erro:
                    raise SystemExit(
                        f"failed to remove invalid packaged ViT-G/14 vision tower {visao}: {erro}"
                    ) from None
            return
        origem_local = pasta_pesos / SUBPASTA_VISAO_PESOS / NOME_SHARD_VISAO
        if origem_local.is_file():
            ok, motivo = validar_shard_visao(origem_local, formato="vit_g14")
            if not ok:
                raise SystemExit(
                    f"pre-extracted ViT-G/14 vision tower {origem_local} is invalid ({motivo}); "
                    f"remove it and run 'napkin pull {modelo_id}' or 'napkin package {modelo_id}' again"
                )
            print(f"Copying ViT-G/14 vision tower from {origem_local} ...", flush=True)
            try:
                _copiar_arquivo_atomico(origem_local, visao)
            except OSError as erro:
                raise SystemExit(f"vision tower copy failed from {origem_local} to {visao}: {erro}") from None
            return
        raise SystemExit(
            f"ViT-G/14 vision shard not found in {pasta_pesos}: download the checkpoint first with "
            f"'napkin pull {modelo_id}' (or install engine-only artifacts without vision)"
        )
    if formato_visao == "pixtral":
        origem_local = pasta_pesos / SUBPASTA_VISAO_PESOS / NOME_SHARD_VISAO
        if origem_local.is_file():
            ok, motivo = validar_shard_visao(origem_local, formato="pixtral")
            if not ok:
                raise SystemExit(
                    f"pre-extracted Pixtral vision tower {origem_local} is invalid ({motivo}); "
                    f"remove it and run 'napkin pull {modelo_id}' or 'napkin package {modelo_id}' again"
                )
            print(f"Copying Pixtral vision tower from {origem_local} ...", flush=True)
            recibo_destino = visao.with_name(NOME_RECIBO_VISAO)
            try:
                _copiar_arquivo_atomico(origem_local, visao)
                recibo_local = origem_local.with_name(NOME_RECIBO_VISAO)
                if recibo_local.is_file():
                    _copiar_arquivo_atomico(recibo_local, recibo_destino)
                else:
                    recibo_destino.unlink(missing_ok=True)
            except OSError as erro:
                raise SystemExit(f"vision tower copy failed from {origem_local} to {visao}: {erro}") from None
            return
        repositorio = modelo.get("huggingface") if isinstance(modelo, dict) else None
        revisao = modelo.get("revision") if isinstance(modelo, dict) else None
        if not isinstance(repositorio, str) or not repositorio or not isinstance(revisao, str) or not revisao:
            raise SystemExit(f"{modelo_id}: catalog entry is missing huggingface/revision for Pixtral extraction")
        try:
            from .converters import conversor_mistral5
        except ModuleNotFoundError as erro:
            raise SystemExit(
                f"missing dependency {erro.name!r} required to extract the Pixtral vision tower: "
                "run installer/install.ps1 or install the required packages"
            ) from None
        try:
            pesos_locais = pasta_pesos if conversor_mistral5.tem_shards_da_visao(pasta_pesos) else None
            if pesos_locais is not None:
                print(f"Extracting Pixtral vision tower from {pesos_locais} ...", flush=True)
            else:
                if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
                    print("Tip: set HF_TOKEN for faster Hugging Face downloads.", flush=True)
                print(f"Downloading Pixtral vision tower for {modelo_id} from {repositorio} (~3.11 GiB) ...", flush=True)
            conversor_mistral5.extrair_torre_visao_mistral5(visao.parent, repositorio=repositorio, revisao=revisao,
                                                            pasta_pesos=pesos_locais)
        except urllib.error.HTTPError as erro:
            if erro.code in (401, 403):
                raise SystemExit(
                    f"Hugging Face denied access to {repositorio} (HTTP {erro.code}): set HF_TOKEN and try again"
                ) from None
            raise SystemExit(
                f"Pixtral vision tower download failed for {repositorio} (HTTP {erro.code}): {erro.reason}"
            ) from None
        except urllib.error.URLError as erro:
            raise SystemExit(f"Pixtral vision tower download failed for {repositorio}: {erro.reason}") from None
        except (RuntimeError, ValueError, OSError) as erro:
            raise SystemExit(f"Pixtral vision tower extraction failed for {modelo_id}: {erro}") from None
        ok, motivo = validar_shard_visao(visao, formato="pixtral")
        if not ok:
            raise SystemExit(f"extracted Pixtral vision tower {visao} failed validation: {motivo}")
        return
    conversor = modelo.get("converter") if isinstance(modelo, dict) else None
    if conversor is not None:
        tipo_conv = conversor.get("type") if isinstance(conversor, dict) else None
        if tipo_conv != "qwen4_mxfp4_plefp8":
            raise SystemExit(f"{modelo_id}: unsupported converter type {tipo_conv!r} in {CATALOGO}")
        origem_local = pasta_pesos / SUBPASTA_VISAO_PESOS / NOME_SHARD_VISAO
        if origem_local.is_file():
            ok, motivo = validar_shard_visao(origem_local)
            if not ok:
                raise SystemExit(
                    f"pre-extracted vision tower {origem_local} is invalid ({motivo}); "
                    f"remove it and run 'napkin pull {modelo_id}' or 'napkin package {modelo_id}' again"
                )
            print(f"Copying vision tower from {origem_local} ...", flush=True)
            recibo_destino = visao.with_name(NOME_RECIBO_VISAO)
            try:
                _copiar_arquivo_atomico(origem_local, visao)
                recibo_local = origem_local.with_name(NOME_RECIBO_VISAO)
                if recibo_local.is_file():
                    _copiar_arquivo_atomico(recibo_local, recibo_destino)
                else:
                    recibo_destino.unlink(missing_ok=True)
            except OSError as erro:
                raise SystemExit(f"vision tower copy failed from {origem_local} to {visao}: {erro}") from None
            return
        repositorio = modelo.get("huggingface")
        revisao = conversor.get("revision")
        if not isinstance(repositorio, str) or not repositorio or not isinstance(revisao, str) or not revisao:
            raise SystemExit(f"{modelo_id}: catalog entry is missing huggingface/converter.revision for vision extraction")
        try:
            from .converters import conversor_qwen4
        except ModuleNotFoundError as erro:
            if erro.name == "numpy":
                raise SystemExit(
                    "numpy is required to extract the vision tower for this model: "
                    "run installer/install.ps1 or 'pip install numpy'"
                ) from None
            raise
        if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
            print("Tip: set HF_TOKEN for faster Hugging Face downloads.", flush=True)
        print(f"Downloading vision tower for {modelo_id} from {repositorio} (~852 MiB) ...", flush=True)
        try:
            conversor_qwen4.extrair_torre_visao_qwen4(visao.parent, repositorio=repositorio, revisao=revisao)
        except urllib.error.HTTPError as erro:
            if erro.code in (401, 403):
                raise SystemExit(
                    f"Hugging Face denied access to {repositorio} (HTTP {erro.code}): set HF_TOKEN and try again"
                ) from None
            raise SystemExit(
                f"vision tower download failed for {repositorio} (HTTP {erro.code}): {erro.reason}"
            ) from None
        except urllib.error.URLError as erro:
            raise SystemExit(f"vision tower download failed for {repositorio}: {erro.reason}") from None
        except (RuntimeError, ValueError, OSError) as erro:
            raise SystemExit(f"vision tower extraction failed for {modelo_id}: {erro}") from None
        ok, motivo = validar_shard_visao(visao)
        if not ok:
            raise SystemExit(f"extracted vision tower {visao} failed validation: {motivo}")
        return

    from .converters import conversor_torre_visao
    if not (pasta_pesos / "config.json").is_file():
        raise SystemExit(f"weights of {modelo_id} not found in {pasta_pesos}: the vision tower is extracted "
                         f"from them (download with 'napkin pull {modelo_id}', or pass --weights <folder>)")
    print(f"Extracting the vision tower from {pasta_pesos} ...", flush=True)
    try:
        conversor_torre_visao.extrair_torre_visao(pasta_pesos, visao.parent)
    except (RuntimeError, ValueError, OSError) as erro:
        raise SystemExit(f"vision tower extraction failed from {pasta_pesos}: {erro}") from None
    ok, motivo = validar_shard_visao(visao)
    if not ok:
        raise SystemExit(f"extracted vision tower {visao} failed validation: {motivo}")


def caminho_molde(modelo_id: str) -> Path:
    """Caminho do molde versionado de um modelo.

    @param modelo_id Id do catálogo.
    @return Path `models/engines/<id>.json`.
    """
    return PASTA_MOLDES / f"{modelo_id}.json"


def carregar_molde(modelo_id: str) -> dict:
    """Lê e confere o molde do pacote do motor de um modelo.

    @param modelo_id Id do catálogo.
    @return dict O molde.
    @throws SystemExit Sem molde para o modelo, ou molde de outro modelo, sem programas ou com a versão desconhecida.
    @llmdoc Só a versão 1 existe.
    """
    caminho = caminho_molde(modelo_id)
    if not caminho.is_file():
        raise SystemExit(f"no engine package template for {modelo_id} ({caminho}): this model cannot be served yet")
    molde = json.loads(caminho.read_text(encoding="utf-8"))
    if molde.get("versao") != 1 or molde.get("modelo") != modelo_id or not molde.get("programas"):
        raise SystemExit(f"invalid engine package template {caminho}")
    return molde


def molde_do_modelo(modelo: dict) -> dict:
    """Molde de uma entrada do catálogo ou de uma variante importada.

    @param modelo Entrada de `cli.todos_modelos`.
    @return dict O molde do modelo que dá o motor. O da variante leva o id dela em `modelo`, e `variante` verdadeiro.
    @throws SystemExit As de `carregar_molde`.
    """
    molde = carregar_molde(id_motor(modelo))
    return (
        {**molde, "modelo": modelo["id"], "modelo_base": id_motor(modelo), "variante": True}
        if modelo.get("base")
        else molde
    )


def combinacoes(molde: dict, *, incluir_yarn: bool = False) -> list[tuple[int, int]]:
    """Combinações (vagas, contexto) que o molde permite.

    @param molde Molde do modelo.
    @param incluir_yarn Verdadeiro para incluir contextos que exigem YaRN opt-in (`yarn_fator > 1`).
    @return list[tuple[int, int]] Pares em ordem de vagas e, dentro delas, de contexto decrescente.
    @llmdoc Contextos com `yarn_fator` só entram com `incluir_yarn=True` (`--yarn`), preservando o modo nativo `δ = 0`.
    """
    contextos = sorted((int(c) for c, prog in molde["programas"].items() if incluir_yarn or not prog.get("yarn_fator")),
                       reverse=True)
    return [(vagas, contexto) for vagas in sorted(int(v) for v in molde["opcoes_por_vagas"]) for contexto in contextos]


def memoria_combinacao(molde: dict, vagas: int, contexto: int, *, kv_cache: str = "bf16",
                       kv_pool_tokens: int | None = None) -> dict | None:
    """Calcula ou consulta o orçamento de memória (GPU e RAM, em GiB) para `(vagas, contexto, kv_cache, kv_pool)`.

    @param molde Molde do modelo.
    @param vagas Vagas do lote.
    @param contexto Contexto lógico por vaga.
    @param kv_cache `"bf16"` ou `"fp8"`.
    @param kv_pool_tokens Capacidade total do pool KV compartilhado em tokens (ou None para o padrão do modelo).
    @return dict | None `{"gpu_gib": float, "host_gib": float}` ou None se combinação sem medição nem modelo paramétrico.
    @llmdoc Em BF16 sem `--kv-pool`, preserva exatamente as medições gravadas em `molde["memoria"]`. Com `--kv-pool`,
            `kv_cache="fp8"` ou contextos longos nativos (512k/1M) cobertos por `molde["kv_modelo"]`, calcula
            `base_gpu_gib + vagas * por_vaga_gpu_gib + (tokens_kv * bytes_por_token) / GiB` e
            `base_host_gib + vagas * por_vaga_host_gib` a partir da fórmula física calibrada na GPU.
    """
    medidas = molde.get("memoria", {})
    chave = chave_combinacao(vagas, contexto)
    if kv_pool_tokens is None and kv_cache == kv_cache_padrao(molde) and chave in medidas:
        return medidas[chave]
    kv_mod = molde.get("kv_modelo")
    if isinstance(kv_mod, dict):
        bpt = int(kv_mod["bytes_por_token_fp8"] if kv_cache == "fp8" else kv_mod["bytes_por_token_bf16"])
        if kv_pool_tokens is not None:
            tokens_kv = int(kv_pool_tokens)
        elif kv_cache == "fp8" and kv_mod.get("pool_padrao_tokens_fp8"):
            padrao_pool = max(int(kv_mod["pool_padrao_tokens_fp8"]), int(contexto))
            tokens_kv = min(vagas * contexto, padrao_pool)
        else:
            tokens_kv = vagas * contexto
        base_gpu = float(kv_mod["base_gpu_gib"])
        por_vaga_gpu = float(kv_mod["por_vaga_gpu_gib"])
        fator_gpu_kv = float(kv_mod["fator_gpu_kv"])
        base_host = float(kv_mod["base_host_gib"])
        por_vaga_host = float(kv_mod["por_vaga_host_gib"])
        fator_host_kv = float(kv_mod["fator_host_kv"])
        kv_gib = (tokens_kv * bpt) / GIB
        gpu_gib = round(base_gpu + vagas * por_vaga_gpu + kv_gib * fator_gpu_kv, 2)
        host_gib = round(base_host + vagas * por_vaga_host + kv_gib * fator_host_kv, 2)
        return {"gpu_gib": gpu_gib, "host_gib": host_gib}
    return medidas.get(chave)


def _piso_exigencia_motor_gpu_bytes(molde: dict, vagas: int, contexto: int, *, kv_cache: str = "bf16",
                                    kv_pool_tokens: int | None = None) -> int:
    """Piso mínimo real de memória GPU exigido pelo motor C++ (`servir_lote_justaposto.h`) na abertura da sessão.

    @param molde Molde do modelo (`models/engines/<id>.json`).
    @param vagas Vagas do lote.
    @param contexto Contexto lógico por vaga.
    @param kv_cache `"bf16"` ou `"fp8"`.
    @param kv_pool_tokens Capacidade explícita `--kv-pool` em tokens, ou None para dimensionamento automático do motor.
    @return int Bytes mínimos de GPU exigidos pelo motor (`0` quando `exigencia_motor` não se aplica).
    @llmdoc Alinha `escolher_combinacao` à mesma fórmula de `servir_lote_justaposto.h` e `coordenador_multimodelo.py`
            para nunca escolher um perfil que o motor recuse na abertura (achado B1): sem `--kv-pool`, soma `fixo_mib`
            (`RESERVA_ENGRAM` inclusa), `vagas * por_vaga_mib`, `arena_prefill_mib[contexto]`, `256 MiB` de folga para
            alocações pré-checagem (`scratch.temporario_inativo` + sessão NPU E3), `minimo_engram` e `1` contexto de KV;
            com `--kv-pool`, cobra `arena + RESERVA_ENGRAM + 256 MiB + minimo_engram + kv_pool_tokens * bytes_por_token`.
    """
    kv_mod = molde.get("kv_modelo")
    if not isinstance(kv_mod, dict):
        return 0
    motor = kv_mod.get("exigencia_motor")
    if not isinstance(motor, dict):
        return 0
    arena_mib = (motor.get("arena_prefill_mib") or {}).get(str(contexto))
    if arena_mib is None:
        return 0
    bpt = int(kv_mod["bytes_por_token_fp8"] if kv_cache == "fp8" else kv_mod["bytes_por_token_bf16"])
    pedaco_m8b = int((molde.get("lote") or {}).get("lote_pedaco_M8B", 8192))
    minimo_linhas = int(motor["cabecas_engram"]) * (pedaco_m8b + int(vagas) * 8)
    bytes_minimo_engram = minimo_linhas * int(motor["bytes_linha_quente"])
    folga_pre_checagem = 256 * (1 << 20)
    if kv_pool_tokens is not None:
        fixo_bytes = (int(arena_mib) + 2048) * (1 << 20) + folga_pre_checagem
        tokens_min = int(kv_pool_tokens)
    else:
        fixo_bytes = (
            (int(motor["fixo_mib"]) + int(vagas) * int(motor["por_vaga_mib"]) + int(arena_mib)) * (1 << 20)
            + folga_pre_checagem
        )
        tokens_min = int(contexto)
    return fixo_bytes + bytes_minimo_engram + tokens_min * bpt


def combinacoes_medidas(molde: dict, *, kv_cache: str | None = None, kv_pool_tokens: int | None = None,
                        incluir_yarn: bool = False) -> list[tuple[int, int]]:
    """Combinações oferecidas pelo `serve`: as que o molde permite e possuem orçamento de memória (medido ou paramétrico).

    @param molde Molde do modelo.
    @param kv_cache Formato do KV cache (omitido = padrão do molde).
    @param kv_pool_tokens Pool KV em tokens (opcional).
    @param incluir_yarn Incluir contextos que exigem `--yarn`.
    @return list[tuple[int, int]] Pares na ordem de `combinacoes`.
    """
    kv_efetivo = kv_cache if kv_cache is not None else kv_cache_padrao(molde)
    return [(v, c) for v, c in combinacoes(molde, incluir_yarn=incluir_yarn)
            if memoria_combinacao(molde, v, c, kv_cache=kv_efetivo, kv_pool_tokens=kv_pool_tokens) is not None]


def chave_combinacao(vagas: int, contexto: int) -> str:
    """Chave de uma combinação no molde (`<vagas>x<contexto>`).

    @param vagas Vagas.
    @param contexto Tokens por vaga.
    @return str Chave.
    """
    return f"{vagas}x{contexto}"


def _gtt_livre_apu_linux() -> int | None:
    """Lê os bytes livres reais de GTT (`mem_info_gtt_total - mem_info_gtt_used`) da APU integrada no sysfs Linux.

    @return int | None Bytes livres de GTT da APU RDNA 3.5, ou `None` quando o sysfs DRM da APU não está presente.
    @llmdoc Como `hipHostMalloc` no Linux fixa páginas via TTM/GTT do driver `amdgpu`, o transbordo de VRAM para RAM
            nunca pode exceder o `GTT` livre real da APU mesmo quando `MemAvailable` (`livre_host`) é maior.
    """
    if sys.platform != "linux":
        return None
    from . import cli
    dev = cli._selecionar_cartao_apu_drm_linux()
    if dev is None:
        return None
    arq_total = dev / "mem_info_gtt_total"
    arq_usado = dev / "mem_info_gtt_used"
    if not arq_total.is_file() or not arq_usado.is_file():
        return None
    try:
        gtt_total = int(arq_total.read_text(encoding="ascii").strip())
        gtt_usado = int(arq_usado.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    if gtt_total <= 0:
        return None
    return max(0, gtt_total - max(0, gtt_usado))


def _ram_fisica_host_gb_pacote() -> float | None:
    """Obtém a RAM física instalada no host em GiB para dimensionamento de `dflash2_pesos`, com fallback seguro.

    @return float | None Total de RAM física em GiB, ou `None` se indisponível.
    """
    from . import cli
    from .plataforma import memoria_host_total_gb
    try:
        ram = cli.memoria_fisica_gb()
        if ram > 0:
            return float(ram)
    except Exception:
        pass
    try:
        ram_so = memoria_host_total_gb()
        if ram_so > 0:
            return float(ram_so)
    except Exception:
        pass
    return None


def _deve_habilitar_dflash2_perfil(
    molde: dict,
    dados_registro: dict,
    vagas: int,
    contexto: int,
    *,
    kv_cache: str,
    kv_pool_tokens: int | None,
) -> bool:
    """Decide se `dflash2_pesos` deve ser ativado no perfil de `vagas` (`1`, `2` ou `4`).

    @param molde Molde do modelo (`models/engines/<id>.json`).
    @param dados_registro Conteúdo do `compartilhado.json` do residente vivo.
    @param vagas Vagas do perfil (`1`, `2` ou `4`).
    @param contexto Contexto por vaga em tokens.
    @param kv_cache Formato do KV cache (`'bf16'` ou `'fp8'`).
    @param kv_pool_tokens Capacidade opcional do pool KV em tokens.
    @return bool Verdadeiro em todos os perfis de `1`, `2` e `4` vagas quando `molde.get('dflash2')` existe (para o
            DFlash2 acelerar requisições com `B_ativo == 1` mesmo num servidor de 2 ou 4 vagas), exceto em hosts com
            `<= 52 GB` de RAM física e `vagas >= 2` quando a folga de memória GPU está apertada.
    """
    if not molde.get("dflash2"):
        return False
    if vagas <= 1:
        return True
    ram_gb = _ram_fisica_host_gb_pacote()
    if ram_gb is None or ram_gb > 52.0:
        return True
    livre_gpu = ((dados_registro.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
    medida = memoria_combinacao(molde, vagas, contexto, kv_cache=kv_cache, kv_pool_tokens=kv_pool_tokens)
    if not isinstance(livre_gpu, int) or medida is None:
        return False
    margem_extra_dflash2 = int(1.5 * GIB)
    exige_gpu = int((medida["gpu_gib"] + MARGEM_MEMORIA_GIB) * GIB)
    return livre_gpu >= exige_gpu + margem_extra_dflash2


def escolher_combinacao(molde: dict, vagas_pedidas: int | None, contexto_pedido: int | None, livre_gpu: int,
                        livre_host: int, *, kv_cache: str | None = None, kv_pool_tokens: int | None = None,
                        incluir_yarn: bool = False) -> tuple[int, int]:
    """Escolhe a combinação (vagas, contexto) a servir, recusando a que não existe ou não cabe.

    @param molde Molde do modelo.
    @param vagas_pedidas `--slots`, ou None para tentar `molde["vagas_padrao"]` e recuar em ordem decrescente (`4 -> 2 -> 1`).
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe com as vagas testadas.
    @param livre_gpu Memória livre da GPU com o residente pronto, em bytes.
    @param livre_host RAM física disponível agora, em bytes.
    @param kv_cache Formato do KV cache (`"bf16"` ou `"fp8"`, omitido = padrão do molde).
    @param kv_pool_tokens Capacidade total do pool KV em tokens (`--kv-pool`), ou None.
    @param incluir_yarn Verdadeiro com `--yarn` (desbloqueia contextos estendidos via YaRN).
    @return tuple[int, int] Vagas e contexto.
    @throws SystemExit Combinação não oferecida (com a lista das oferecidas) ou que não cabe (com a memória exigida e a
            livre); com `vagas_pedidas` explícito, recusa se aquela quantidade de vagas não couber.
    @llmdoc Quando `vagas_pedidas is None`, testa primeiro `molde["vagas_padrao"]` (ex.: `4`) e, se nenhuma combinação
            couber na memória livre, faz fallback automático pelas demais opções de vagas do molde em ordem decrescente
            (`4 -> 2 -> 1`), escolhendo o maior `(vagas, contexto)` que cabe.
    """
    vagas_padrao = int(molde["vagas_padrao"])
    if vagas_pedidas is not None:
        ordem_vagas = [vagas_pedidas]
    else:
        todas_vagas = sorted((int(v) for v in molde["opcoes_por_vagas"]), reverse=True)
        ordem_vagas = [vagas_padrao] + [v for v in todas_vagas if v != vagas_padrao]
    kv_efetivo = kv_cache if kv_cache is not None else kv_cache_padrao(molde)
    if kv_pool_tokens is not None and contexto_pedido is not None and kv_pool_tokens < contexto_pedido:
        raise SystemExit(
            f"{molde['modelo']}: --kv-pool ({kv_pool_tokens:,} tokens) must be at least --context "
            f"({contexto_pedido:,} tokens)"
        )
    existentes = combinacoes_medidas(molde, kv_cache=kv_efetivo, kv_pool_tokens=kv_pool_tokens,
                                     incluir_yarn=incluir_yarn)
    lista = ", ".join(f"{v}x{c}" for v, c in existentes)
    candidatas: list[tuple[int, int]] = []
    for vagas_cand in ordem_vagas:
        candidatas.extend(
            (v, c) for v, c in existentes
            if v == vagas_cand and (contexto_pedido is None or c == contexto_pedido)
            and (kv_pool_tokens is None or c <= kv_pool_tokens)
        )
    if not candidatas:
        vagas_ref = vagas_pedidas if vagas_pedidas is not None else vagas_padrao
        if kv_pool_tokens is not None and contexto_pedido is None:
            alvo_msg = f"{vagas_pedidas} slot(s)" if vagas_pedidas is not None else "any slot count"
            raise SystemExit(
                f"{molde['modelo']}: --kv-pool ({kv_pool_tokens:,} tokens) is smaller than every available "
                f"context for {alvo_msg} (available: {lista})"
            )
        if contexto_pedido is not None and not incluir_yarn:
            prog_raw = (molde.get("programas") or {}).get(str(contexto_pedido))
            if isinstance(prog_raw, dict) and prog_raw.get("yarn_fator"):
                raise SystemExit(
                    f"{molde['modelo']}: context {contexto_pedido} exceeds native position limit and requires --yarn "
                    f"(opt-in YaRN factor={prog_raw['yarn_fator']}; native available: {lista})"
                )
        if vagas_pedidas is None and contexto_pedido is not None:
            pedido = f"context of {contexto_pedido} tokens"
        else:
            pedido = f"{vagas_ref} slot(s) of {contexto_pedido} tokens" if contexto_pedido else f"{vagas_ref} slot(s)"
        raise SystemExit(f"{molde['modelo']} does not offer {pedido}; available slots x context: {lista}")
    livre_gtt = _gtt_livre_apu_linux() if sys.platform == "linux" else None
    motivos = []
    for v, c in candidatas:
        medida = memoria_combinacao(molde, v, c, kv_cache=kv_efetivo, kv_pool_tokens=kv_pool_tokens)
        assert medida is not None
        piso_motor_gpu = _piso_exigencia_motor_gpu_bytes(
            molde, v, c, kv_cache=kv_efetivo, kv_pool_tokens=kv_pool_tokens
        )
        exige_gpu = max((medida["gpu_gib"] + MARGEM_MEMORIA_GIB) * GIB, float(piso_motor_gpu))
        exige_host = (medida["host_gib"] + MARGEM_MEMORIA_GIB) * GIB
        # No Linux o motor põe em RAM mapeada via GTT o que não cabe na VRAM (memoria_transbordo_linux.h),
        # limitado tanto pela RAM disponível quanto pelo GTT livre real (`gtt_total - gtt_used`) no sysfs da APU.
        transborda = max(0, exige_gpu - livre_gpu) if sys.platform == "linux" else 0
        cabe_gtt = (livre_gtt is None) or (transborda <= livre_gtt)
        if transborda and cabe_gtt and livre_host >= exige_host + transborda:
            return v, c
        if livre_gpu < exige_gpu:
            detalhe_extra = ""
            if transborda:
                detalhe_extra = f" and {livre_host / GIB:.1f} GiB of available RAM"
                if not cabe_gtt and livre_gtt is not None:
                    detalhe_extra += f" ({livre_gtt / GIB:.1f} GiB of free GTT)"
            motivos.append(f"{v}x{c}: needs {exige_gpu / GIB:.1f} GiB of free GPU memory with the weights loaded, "
                           f"this machine has {livre_gpu / GIB:.1f} GiB" + detalhe_extra)
        elif livre_host < exige_host:
            motivos.append(f"{v}x{c}: needs {exige_host / GIB:.1f} GiB of free RAM, this machine has "
                           f"{livre_host / GIB:.1f} GiB available now")
        else:
            return v, c
    raise SystemExit(f"{molde['modelo']}: no slots x context fits this machine ({'; '.join(motivos)}). Choose "
                     f"another with --slots and --context (available: {lista})")


def kv_caches_possiveis(molde: dict, kv_cache: str | None) -> tuple[str, ...]:
    """Formatos de KV cache com que uma combinação pode subir, na ordem em que são tentados.

    @param molde Molde do modelo.
    @param kv_cache Formato explícito (`"bf16"` ou `"fp8"`), ou None para o padrão do molde.
    @return tuple[str, ...] Um formato só, ou o padrão seguido de `"fp8"` quando a falta de memória permite recuar.
    @llmdoc Regra do recuo de `escolher_combinacao_com_kv`.
    """
    if kv_cache is not None:
        return (kv_cache,)
    inicial = kv_cache_padrao(molde)
    recua = inicial != "fp8" and "fp8" in kv_caches_suportados(molde) and isinstance(molde.get("kv_modelo"), dict)
    return (inicial, "fp8") if recua else (inicial,)


def escolher_combinacao_com_kv(molde: dict, vagas_pedidas: int | None, contexto_pedido: int | None, livre_gpu: int,
                               livre_host: int, *, kv_cache: str | None = None, kv_pool_tokens: int | None = None,
                               incluir_yarn: bool = False) -> tuple[int, int, str]:
    """Escolhe `(vagas, contexto, kv_cache)` a servir, recuando automaticamente para KV FP8 se BF16 não couber.

    @param molde Molde do modelo.
    @param vagas_pedidas `--slots`, ou None para fallback automático `4 -> 2 -> 1`.
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe.
    @param livre_gpu Memória livre da GPU com o residente pronto, em bytes.
    @param livre_host RAM física disponível agora, em bytes.
    @param kv_cache Formato explícito (`"bf16"` ou `"fp8"`), ou None para tentar o padrão e recuar a `"fp8"` se faltar GPU/RAM.
    @param kv_pool_tokens Capacidade total do pool KV em tokens (`--kv-pool`), ou None.
    @param incluir_yarn Verdadeiro com `--yarn`.
    @return tuple[int, int, str] `(vagas, contexto, kv_efetivo)`.
    @throws SystemExit Combinação inexistente ou insuficiente mesmo após fallback a `"fp8"` (ou sem fallback quando
            `kv_cache` foi fixado explicitamente pelo usuário).
    @llmdoc Em máquinas de 48 GB e 64 GB, preserva BF16 (`δ = 0`) sempre que ao menos uma combinação elegível couber, e
            ativa automaticamente `kv_cache="fp8"` quando `kv_cache is None` e o orçamento padrão BF16 exceder a memória
            livre (ex.: `1x65536` em 48 GB Windows com ~7,05 GiB livres após os pesos, ou `--slots 4` em 64 GB).
    """
    kv_inicial, *recuo = kv_caches_possiveis(molde, kv_cache)
    try:
        vagas, contexto = escolher_combinacao(
            molde, vagas_pedidas, contexto_pedido, livre_gpu, livre_host,
            kv_cache=kv_inicial, kv_pool_tokens=kv_pool_tokens, incluir_yarn=incluir_yarn,
        )
        return vagas, contexto, kv_inicial
    except SystemExit as erro_bf16:
        if not recuo or "no slots x context fits this machine" not in str(erro_bf16):
            raise
        vagas, contexto = escolher_combinacao(
            molde, vagas_pedidas, contexto_pedido, livre_gpu, livre_host,
            kv_cache="fp8", kv_pool_tokens=kv_pool_tokens, incluir_yarn=incluir_yarn,
        )
        return vagas, contexto, "fp8"


def escolher_perfil(molde: dict, vagas_pedidas: int | None, contexto_pedido: int | None, livre_gpu: int,
                    livre_host: int, *, kv_cache: str | None = None, kv_pool_tokens: int | None = None,
                    incluir_yarn: bool = False, conferir_memoria: bool = True) -> tuple[int, int, str]:
    """Escolhe `(vagas, contexto, kv_cache)` do modelo que tem a máquina só para ele.

    @param molde Molde do modelo.
    @param vagas_pedidas Vagas pedidas, ou None para as que cabem a partir do padrão do molde.
    @param contexto_pedido Contexto pedido, ou None para o maior que cabe.
    @param livre_gpu Memória livre da GPU com os pesos carregados, em bytes (sem uso com `conferir_memoria` falso).
    @param livre_host RAM física disponível, em bytes (idem).
    @param kv_cache Formato explícito, ou None para o padrão do molde, com o recuo a `"fp8"` quando falta memória.
    @param kv_pool_tokens Capacidade do pool KV em tokens (`--kv-pool`), ou None.
    @param incluir_yarn Verdadeiro com `--yarn`.
    @param conferir_memoria Falso com `--no-memory-check` (quem mede uma combinação nova).
    @return tuple[int, int, str] `(vagas, contexto, kv_efetivo)`.
    @throws SystemExit As de `escolher_combinacao_com_kv`; sem a conferência, combinação que o molde não tem.
    """
    if conferir_memoria:
        return escolher_combinacao_com_kv(molde, vagas_pedidas, contexto_pedido, livre_gpu, livre_host, kv_cache=kv_cache,
                                          kv_pool_tokens=kv_pool_tokens, incluir_yarn=incluir_yarn)
    kv_efetivo = kv_cache if kv_cache is not None else kv_cache_padrao(molde)
    vagas = vagas_pedidas if vagas_pedidas is not None else molde["vagas_padrao"]
    # Uma combinação não medida só sobe quando o contexto dela é pedido.
    existentes = (combinacoes_medidas(molde, kv_cache=kv_efetivo, kv_pool_tokens=kv_pool_tokens, incluir_yarn=incluir_yarn)
                  if contexto_pedido is None else combinacoes(molde, incluir_yarn=incluir_yarn))
    contextos = [c for v, c in existentes if v == vagas and (contexto_pedido is None or c == contexto_pedido)]
    if not contextos:
        raise SystemExit(f"{molde['modelo']} has no engine profile for {vagas} slot(s)"
                         f"{f' of {contexto_pedido} tokens' if contexto_pedido else ''}")
    return vagas, contextos[0], kv_efetivo


def sha256_arquivo(caminho: Path) -> str:
    """SHA-256 de um arquivo, lido em pedaços.

    @param caminho Arquivo.
    @return str Hex do SHA-256.
    @throws OSError Arquivo ilegível.
    """
    soma = hashlib.sha256()
    with open(caminho, "rb") as arq:
        while bloco := arq.read(PEDACO_COPIA):
            soma.update(bloco)
    return soma.hexdigest()


def copiar_conferindo(origem: Path, destino: Path, esperado: str) -> None:
    """Copia um arquivo calculando o SHA-256 no caminho e só o põe no nome final se ele bater.

    @param origem Arquivo de origem.
    @param destino Arquivo final.
    @param esperado SHA-256 do molde.
    @return None
    @throws SystemExit SHA-256 diferente do molde (a cópia parcial é apagada).
    @llmdoc A cópia vai para `<destino>.parcial` e só então é renomeada, então um arquivo pela metade nunca fica com o
            nome final.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    soma = hashlib.sha256()
    try:
        with open(origem, "rb") as entrada, open(parcial, "wb") as saida:
            while bloco := entrada.read(PEDACO_COPIA):
                soma.update(bloco)
                saida.write(bloco)
            saida.flush()
            os.fsync(saida.fileno())
        if soma.hexdigest() != esperado:
            raise SystemExit(f"{origem}: SHA-256 {soma.hexdigest()} does not match the template ({esperado})")
        os.replace(parcial, destino)
    except BaseException:
        parcial.unlink(missing_ok=True)
        raise


def listar_arquivos(pasta: Path) -> list[str]:
    """Arquivos de uma pasta, recursivamente, como caminhos relativos com `/`.

    @param pasta Pasta de origem.
    @return list[str] Caminhos relativos em ordem alfabética.
    """
    return sorted(p.relative_to(pasta).as_posix() for p in pasta.rglob("*") if p.is_file())


def registrar_artefatos(modelo_id: str, origem: Path) -> int:
    """Regrava a lista de artefatos do molde a partir de uma pasta de origem.

    @param modelo_id Id do catálogo.
    @param origem Pasta com o leiaute do pacote (`npu\\`, `draft-selection\\`, `dflash2\\`).
    @return int 0.
    @throws SystemExit Pasta vazia ou ausente, ou molde inválido.
    @llmdoc Para quem gera o pacote: todo arquivo da origem entra na lista, com tamanho e SHA-256.
    """
    molde = carregar_molde(modelo_id)
    if not origem.is_dir():
        raise SystemExit(f"{origem} is not a folder")
    arquivos = listar_arquivos(origem)
    if not arquivos:
        raise SystemExit(f"{origem} is empty")
    molde["artefatos"] = [{"caminho": rel, "bytes": (origem / rel).stat().st_size,
                           "sha256": sha256_arquivo(origem / rel)} for rel in arquivos]
    caminho = caminho_molde(modelo_id)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(json.dumps(molde, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, caminho)
    total = sum(a["bytes"] for a in molde["artefatos"])
    print(f"{caminho}: {len(arquivos)} artifacts, {total / 1e9:.2f} GB", flush=True)
    return 0


def escapar_quoted(texto: str) -> str:
    """Escapa um texto para o `std::quoted` do C++ (barra invertida e aspas).

    @param texto Texto cru.
    @return str Texto escapado, sem as aspas de fora.
    """
    return texto.replace("\\", "\\\\").replace('"', '\\"')


def desescapar_quoted(texto: str) -> str:
    """Desfaz o escape do `std::quoted` do C++.

    @param texto Texto escapado, sem as aspas de fora.
    @return str Texto cru.
    """
    return re.sub(r"\\(.)", r"\1", texto)


def reescrever_e3(arquivo: Path) -> None:
    """Aponta os caminhos de um `.e3` para os binários instalados ao lado dele.

    @param arquivo `.e3` instalado em `kernels\\<id>\\npu`.
    @return None
    @throws SystemExit Linha de caminho sem o binário correspondente instalado, ou `.e3` sem nenhuma linha de caminho.
    @llmdoc Cada caminho vira `<pasta do .e3>\\<nome do .e3 sem extensão>\\<o resto do caminho original depois da pasta
            de mesmo nome>`, absoluto (o IR do HOST pode estar numa subpasta `.prj`). Os tamanhos e SHA-256
            declarados ficam como estão (são dos binários, que não mudam).
    """
    pasta_binarios = arquivo.with_suffix("")
    linhas = arquivo.read_text(encoding="utf-8").splitlines()
    trocadas = 0
    for i, linha in enumerate(linhas):
        achado = LINHA_CAMINHO_E3.match(linha)
        if not achado:
            continue
        partes = desescapar_quoted(achado.group(2)).replace("/", "\\").split("\\")
        if pasta_binarios.name not in partes:
            raise SystemExit(f"{arquivo}: {achado.group(1)} path is not inside a {pasta_binarios.name} folder")
        novo = pasta_binarios.joinpath(*partes[partes.index(pasta_binarios.name) + 1:])
        if not novo.is_file():
            raise SystemExit(f"{arquivo}: {novo} not found")
        linhas[i] = f'{achado.group(1)} "{escapar_quoted(str(novo))}"{achado.group(3)}'
        trocadas += 1
    if not trocadas:
        raise SystemExit(f"{arquivo}: no binary path found")
    arquivo.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def instalar_pacote(modelo_id: str, origem: Path, pasta_pacote: Path, pasta_pesos: Path,
                    modelo: dict | None = None, *, com_visao: bool = True) -> int:
    """Instala o pacote do motor de um modelo em `kernels\\<id>` a partir de uma pasta de origem.

    @param modelo_id Id do catálogo.
    @param origem Pasta com o leiaute do pacote.
    @param pasta_pacote Pasta `kernels\\<id>` (a do build do modelo).
    @param pasta_pesos Pasta dos pesos do modelo (para a torre de visão).
    @param modelo Entrada do catálogo do modelo (opcional; lida de `models/catalog.json` quando omitida).
    @param com_visao Falso instala só o motor: a variante importada traz a própria torre de visão.
    @return int 0.
    @throws SystemExit Molde sem artefatos, artefato ausente na origem, SHA-256 diferente, `.e3` sem binário ou falha
            ao garantir a torre de visão.
    @llmdoc Artefato já instalado com o mesmo tamanho e SHA-256 não é copiado de novo; o `.e3` é sempre recopiado e
            reescrito. A torre de visão só é gerada ou copiada se faltar ou falhar na validação de cabeçalho. O recibo
            `package-receipt.json` vai por último: sem ele, o pacote não conta como instalado.
    """
    molde = carregar_molde(modelo_id)
    artefatos = molde["artefatos"]
    sem_artefatos_nativo = (molde.get("motor_nativo") == "mistral5")
    if not artefatos and not sem_artefatos_nativo:
        raise SystemExit(f"the template of {modelo_id} lists no artifacts: record them first with --record")
    faltam = [a["caminho"] for a in artefatos if not (origem / a["caminho"]).is_file()]
    if faltam:
        raise SystemExit(f"{len(faltam)} artifacts missing in {origem}, e.g. {faltam[0]}")
    recibo = pasta_pacote / NOME_RECIBO
    recibo.unlink(missing_ok=True)
    reescrever = {e.replace("\\", "/") for e in molde.get("npu_e3", [])}
    total = sum(a["bytes"] for a in artefatos)
    feito = 0
    imprimiu_progresso = False
    try:
        for artefato in artefatos:
            destino = pasta_pacote / artefato["caminho"]
            pronto = (artefato["caminho"] not in reescrever and destino.is_file()
                      and destino.stat().st_size == artefato["bytes"] and sha256_arquivo(destino) == artefato["sha256"])
            if not pronto:
                copiar_conferindo(origem / artefato["caminho"], destino, artefato["sha256"])
            feito += artefato["bytes"]
            print(f"\r  {feito / 1e9:6.2f} / {total / 1e9:.2f} GB  {artefato['caminho'][:60]:<60}", end="", flush=True)
            imprimiu_progresso = True
    except BaseException:
        if imprimiu_progresso:
            print(flush=True)
        raise
    if imprimiu_progresso:
        print(flush=True)
    for e3 in sorted(reescrever):
        reescrever_e3(pasta_pacote / e3)
    if molde.get("visao") and com_visao:
        instalar_visao(molde, pasta_pacote, pasta_pesos, modelo)
    conteudo = {"modelo": modelo_id, "versao_molde": molde["versao"], "artefatos": len(artefatos), "bytes": total,
                "origem": str(origem), "instalado_em": datetime.datetime.now().isoformat(timespec="seconds")}
    recibo.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Engine package of {modelo_id} installed in {pasta_pacote} ({len(artefatos)} artifacts, "
          f"{total / 1e9:.2f} GB)", flush=True)
    return 0


def instalar_visao(molde: dict, pasta_pacote: Path, pasta_pesos: Path, modelo: dict | None = None) -> None:
    """Instala só a torre de visão do modelo oficial num pacote.

    @param molde Molde do modelo, com `visao`.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_pesos Pasta dos pesos do modelo.
    @param modelo Entrada do catálogo (opcional; lida de `models/catalog.json` quando omitida).
    @return None
    @throws SystemExit Os de `_garantir_torre_visao`.
    """
    _garantir_torre_visao(molde["modelo"], _caminho_relativo(pasta_pacote, molde["visao"]), pasta_pesos, modelo=modelo,
                          formato_visao=molde.get("formato_visao", "qwen"))


def _shard_visao_vitg14_no_checkpoint(base_pesos: Path) -> Path | None:
    """Localiza o shard dedicado da torre `ViT-G/14` (`model-00004-of-00004.safetensors`) via `model.safetensors.index.json`.

    @param base_pesos Pasta de pesos do modelo (`weights/<id>`).
    @return Path | None Caminho do shard visual listado no índice quando existente no disco, ou `None`.
    """
    arq_idx = base_pesos / "model.safetensors.index.json"
    if not arq_idx.is_file():
        return None
    try:
        wm = (json.loads(arq_idx.read_text(encoding="utf-8")) or {}).get("weight_map")
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(wm, dict):
        return None
    nome_shard = wm.get("model.vision_projection.weight")
    if not isinstance(nome_shard, str) or not nome_shard:
        return None
    try:
        cand = _caminho_relativo(base_pesos, nome_shard)
    except SystemExit:
        return None
    return cand if cand.is_file() else None


def resolver_shard_visao(molde: dict, pasta_pacote: Path,
                         pasta_pesos: Path | None = None) -> tuple[Path, bool, str]:
    """Resolve e valida de forma única o caminho de `torre_visao.safetensors` para `conferir_pacote` e `argv_combinacao`.

    @param molde Molde do modelo.
    @param pasta_pacote Pasta `kernels/<id>`.
    @param pasta_pesos Pasta efetiva dos pesos (opcional; padrão `pasta_pesos_raiz() / molde["modelo"]`).
    @return tuple[Path, bool, str] `(caminho, valido, motivo)`.
    @llmdoc Fonte única de resolução: se o shard existir em `pasta_pacote`, ele vence e DEVE ser válido (um shard
            truncado em `kernels/<id>` nunca é ignorado em favor de outro caminho). Somente quando `pasta_pacote` não
            possui o arquivo e o modelo é nativo (`glimmer15` ou `mistral5` sem artefatos), recorre à subpasta de visão
            dentro de `pasta_pesos` (ou, no `glimmer15`, ao shard `model-00004-of-00004.safetensors` do checkpoint
            oficial `Muse-Glimmer-1.5-30B-INT4`). A variante importada tem a própria torre em `pasta_pesos`, e só ela
            vale: a de `kernels/<id>` é a do modelo do catálogo.
    """
    formato_visao = molde.get("formato_visao", "qwen")
    candidato_pacote = _caminho_relativo(pasta_pacote, molde["visao"])
    variante = bool(molde.get("variante"))
    if candidato_pacote.is_file() and not variante:
        ok, motivo = validar_shard_visao(candidato_pacote, formato=formato_visao)
        return candidato_pacote, ok, motivo
    if variante or molde.get("motor_nativo") == "glimmer15" or (
        molde.get("motor_nativo") == "mistral5" and not molde["artefatos"]
    ):
        if pasta_pesos is None:
            from .cli import pasta_pesos_raiz
            base_pesos = pasta_pesos_raiz() / molde["modelo"]
        else:
            base_pesos = pasta_pesos
        candidato_pesos = _caminho_relativo(base_pesos, molde["visao"])
        if candidato_pesos.is_file() or molde.get("motor_nativo") != "glimmer15":
            ok, motivo = validar_shard_visao(candidato_pesos, formato=formato_visao)
            return candidato_pesos, ok, motivo
        shard_ckpt = _shard_visao_vitg14_no_checkpoint(base_pesos)
        if shard_ckpt is not None:
            ok, motivo = validar_shard_visao(shard_ckpt, formato=formato_visao)
            return shard_ckpt, ok, motivo
        return candidato_pesos, False, "file not found"
    return candidato_pacote, False, "file not found"


def resolver_pasta_dflash2(molde: dict, pasta_pacote: Path,
                           pasta_pesos: Path | None = None) -> tuple[Path, bool, str]:
    """Resolve e valida a pasta do proponente `DFlash2` (`dflash2/`) em `pasta_pacote` ou em `pasta_pesos`.

    @param molde Molde do modelo (`models/engines/<id>.json`).
    @param pasta_pacote Pasta `kernels/<id>`.
    @param pasta_pesos Pasta efetiva dos pesos (opcional; padrão `pasta_pesos_raiz() / molde["modelo"]`).
    @return tuple[Path, bool, str] `(caminho_resolvido, valido, motivo)`.
    @llmdoc Nos Qwen o drafter vem empacotado em `kernels/<id>/dflash2`; no Muse Glimmer 1.5 o `napkin pull` baixa
            direto o drafter oficial QAT INT4 em `weights/<id>/dflash2`. Consulta primeiro `pasta_pacote` e depois
            `pasta_pesos`, acusando falta explícita em `conferir_pacote` se nenhum dos dois tiver `config.json` e pesos.
            Na variante importada, a pasta dela vem primeiro; sem drafter próprio, vale o do modelo base, porque o alvo
            confere cada token proposto.
    """
    rel = molde.get("dflash2")
    if not rel:
        return pasta_pacote, False, "dflash2 not configured"

    def _pasta_df2_valida(p: Path) -> bool:
        if not p.is_dir() or not (p / "config.json").is_file():
            return False
        arq_idx = p / "model.safetensors.index.json"
        if arq_idx.is_file():
            try:
                wm = (json.loads(arq_idx.read_text(encoding="utf-8")) or {}).get("weight_map")
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(wm, dict) or not wm:
                return False
            shards = {str(s) for s in wm.values() if isinstance(s, str) and s}
            return bool(shards) and all((p / sh).is_file() for sh in shards)
        return (p / "model.safetensors").is_file()

    from .cli import pasta_pesos_raiz
    raiz_padrao = pasta_pesos_raiz()
    if pasta_pesos is None:
        raiz_pesos = raiz_padrao
        base_pesos = raiz_pesos / molde["modelo"]
    else:
        base_pesos = pasta_pesos
        raiz_pesos = pasta_pesos.parent
    cand_pacote = _caminho_relativo(pasta_pacote, rel)
    cand_pesos = _caminho_relativo(base_pesos, rel)
    if molde.get("variante"):
        modelo_base_id = molde.get("modelo_base")
        if isinstance(modelo_base_id, str) and modelo_base_id:
            cand_pesos_base = _caminho_relativo(raiz_pesos / modelo_base_id, rel)
            cand_pesos_raiz = _caminho_relativo(raiz_padrao / modelo_base_id, rel)
            if cand_pesos_raiz != cand_pesos_base:
                candidatos: tuple[Path, ...] = (cand_pesos, cand_pacote, cand_pesos_base, cand_pesos_raiz)
            else:
                candidatos = (cand_pesos, cand_pacote, cand_pesos_base)
        else:
            candidatos = (cand_pesos, cand_pacote)
    else:
        candidatos = (cand_pacote, cand_pesos)
    for candidato in candidatos:
        if _pasta_df2_valida(candidato):
            return candidato, True, "ok"

    padrao = cand_pesos if molde.get("motor_nativo") == "glimmer15" else cand_pacote
    return padrao, False, "dflash2 checkpoint missing config.json or safetensors"


def conferir_pacote(molde: dict, pasta_pacote: Path, pasta_pesos: Path | None = None) -> list[str]:
    """Diz o que falta num pacote instalado.

    @param molde Molde do modelo.
    @param pasta_pacote Pasta `kernels/<id>`.
    @param pasta_pesos Pasta efetiva de pesos (opcional, repassada a `resolver_shard_visao` quando diferente do padrão).
    @return list[str] Faltas (vazia = pronto): biblioteca do motor, recibo, artefatos e torre de visão.
    @llmdoc Confere existência e tamanho dos artefatos (SHA-256 é conferido na instalação) e valida o cabeçalho e o
            tamanho exato de `torre_visao.safetensors` pelo mesmo `resolver_shard_visao` que `argv_combinacao` usa.
    """
    precisa_recibo = not (molde.get("motor_nativo") == "mistral5" and not molde["artefatos"])
    obrigatorios = (NOME_DLL_MOTOR, NOME_RECIBO) if precisa_recibo else (NOME_DLL_MOTOR,)
    faltas = [n for n in obrigatorios if not (pasta_pacote / n).is_file()]
    reescrever = {e.replace("\\", "/") for e in molde.get("npu_e3", [])}
    for artefato in molde["artefatos"]:
        caminho_rel = artefato["caminho"].replace("\\", "/")
        destino = pasta_pacote / caminho_rel
        if not destino.is_file() or (caminho_rel not in reescrever
                                     and destino.stat().st_size != artefato["bytes"]):
            faltas.append(artefato["caminho"])
    if molde.get("visao"):
        _, ok, _ = resolver_shard_visao(molde, pasta_pacote, pasta_pesos=pasta_pesos)
        if not ok:
            faltas.append(molde["visao"])
    if molde.get("dflash2"):
        _, ok_df2, _ = resolver_pasta_dflash2(molde, pasta_pacote, pasta_pesos=pasta_pesos)
        if not ok_df2:
            faltas.append(molde["dflash2"])
    return faltas


def argv_combinacao(molde: dict, vagas: int, contexto: int, pasta_pacote: Path, contrato: dict, motor_dll: str,
                    gdn_mxfp4: int, *, incluir_yarn: bool = False) -> list:
    """Argv do motor de uma combinação (vagas, contexto), com os marcadores do molde trocados.

    @param molde Molde do modelo.
    @param vagas 1, 2 ou 4.
    @param contexto Tokens por vaga (uma chave de `programas`).
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param contrato `contrato_carga` do registro (`pesos`).
    @param motor_dll Biblioteca compartilhada do motor (vai no argv[0]).
    @param gdn_mxfp4 Modo do residente vivo.
    @param incluir_yarn Verdadeiro com `--yarn`.
    @return list[str] Argv completo.
    @throws SystemExit Combinação fora de `combinacoes` ou marcador desconhecido.
    """
    if (vagas, contexto) not in combinacoes(molde, incluir_yarn=incluir_yarn):
        raise SystemExit(f"{molde['modelo']} has no engine profile for {vagas}x{contexto}")
    programas = molde["programas"][str(contexto)]
    visao_resolvida = ""
    if molde.get("visao"):
        pasta_pesos_reg = Path(contrato["pesos"]) if contrato.get("pesos") else None
        caminho_visao, ok_visao, motivo_visao = resolver_shard_visao(molde, pasta_pacote, pasta_pesos=pasta_pesos_reg)
        if not ok_visao:
            raise SystemExit(
                f"{molde['modelo']}: invalid or missing vision tower at {caminho_visao} ({motivo_visao})"
            )
        visao_resolvida = str(caminho_visao)
    valores = {"pacote": str(pasta_pacote),
               "contexto": str(contexto),
               "quente_linhas": str(programas["quente_linhas"]) if "quente_linhas" in programas else "",
               "gdn_mxfp4": str(gdn_mxfp4),
               "visao": visao_resolvida}

    def trocar(texto: str) -> str:
        def valor(achado: re.Match) -> str:
            if not valores.get(achado.group(1)):
                raise SystemExit(f"unknown placeholder {achado.group(0)} in the template of {molde['modelo']}")
            return valores[achado.group(1)]
        trocado = re.sub(r"\{([a-z0-9_]+)\}", valor, texto)
        if "{" in trocado or "}" in trocado:
            raise SystemExit(f"malformed placeholder in {texto!r} of the template of {molde['modelo']}")
        return trocado

    cabeca = [motor_dll, f"pesos={contrato['pesos']}"]
    return [*cabeca, *(normalizar_caminho_molde(trocar(a)) for a in molde["argv"] + molde["opcoes_por_vagas"][str(vagas)])]


def gravar_json(caminho: Path, dados: dict) -> None:
    """Grava um JSON de forma atômica.

    @param caminho Destino.
    @param dados Conteúdo.
    @return None
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(json.dumps(dados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, caminho)


def kv_caches_suportados(molde: dict) -> tuple[str, ...]:
    """Devolve os formatos de KV cache aceitos pelo molde, na ordem de oferta.

    @param molde Molde carregado por `carregar_molde`.
    @return tuple[str, ...] `("fp8",)` para motores nativos FP8-only (`mistral5`), ou `("bf16", "fp8")`.
    @llmdoc Fonte única de verdade compartilhada por `kv_cache_padrao`, `montar_configuracao`, `cli` e o coordenador.
    """
    if molde.get("motor_nativo") == "mistral5":
        return ("fp8",)
    return ("bf16", "fp8")


def kv_cache_padrao(molde: dict) -> str:
    """Devolve o formato padrão de KV cache validado contra `kv_caches_suportados(molde)`.

    @param molde Molde carregado por `carregar_molde`.
    @return str Formato padrão válido (`"bf16"` ou `"fp8"`).
    @throws SystemExit Se o molde declarar `kv_cache_padrao` fora de `kv_caches_suportados(molde)`.
    @llmdoc Regra única de `cli.configuracao_do_modelo`, `cli.perguntar_kv_cache` e do coordenador.
    """
    suportados = kv_caches_suportados(molde)
    padrao = molde.get("kv_cache_padrao")
    if padrao is None:
        return suportados[0]
    if padrao not in suportados:
        raise SystemExit(
            f"{molde.get('modelo', '?')}: template declares unsupported kv_cache_padrao={padrao!r} "
            f"(supported: {', '.join(suportados)})"
        )
    return str(padrao)


def montar_configuracao(molde: dict, registro: Path, dados_registro: dict, vagas: int, contexto: int,
                        pasta_pacote: Path, pasta_motor: Path, gdn_mxfp4: int, modo: str,
                        kv_cache: str = "bf16",
                        kv_pool_tokens: int | None = None, usar_yarn: bool = False,
                        modo_eco: bool = False, sem_npu: bool = False,
                        identificador_posse: str | None = None, kv_preguicoso: bool = False) -> Path:
    """Monta o manifesto da combinação e a configuração do motor real para o residente vivo.

    @param molde Molde do modelo.
    @param registro Caminho do `compartilhado.json`.
    @param dados_registro Conteúdo do registro.
    @param vagas 1, 2 ou 4.
    @param contexto Tokens por vaga.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_motor Pasta `dados\\motor` (manifestos, configuração e trocas).
    @param gdn_mxfp4 Modo do residente vivo.
    @param modo "fast" ou "normal" (só no nome dos arquivos).
    @param kv_cache Formato do KV cache QSA: `"bf16"` (padrão δ=0) ou `"fp8"` (opt-in OCP FP8 E4M3FN).
    @param kv_pool_tokens Capacidade total do pool KV compartilhado em tokens (`--kv-pool`, múltiplo de 16), ou None.
    @param usar_yarn Verdadeiro com `--yarn` para habilitar contextos com `yarn_fator > 1`.
    @param modo_eco Verdadeiro com `--eco-mode` (`< 40 W`, injeta `prefill_NPU_moe_lotes=eco` nos motores Qwen ou
           `prefill_NPU_lookahead=maximo` no `Mistral 5 Nano`).
    @param identificador_posse Nome da trava da GPU por modelo, no serviço que pode ter vários; None usa a trava única.
    @return Path A configuração (`<id>-<modo>-<N>x<T>.json`), conferida por `conferir_perfis_vagas`.
    @throws SystemExit Combinação inexistente ou marcador desconhecido; ValueError perfil recusado pelo servidor.
    """
    from .server.motor.protocolo_lote import ROTA_LOTE_GPU, ROTA_LOTE_NPU
    from .server.motor.real import conferir_perfis_vagas

    if (molde.get("lote") or {}).get("lote_rota") != ROTA_LOTE_NPU:
        raise SystemExit(f"{molde['modelo']}: NPU_entrada is required in the engine template")
    estado_reg = dados_registro.get("estado") or {}
    sem_npu_efetivo = bool(
        sem_npu
        or dados_registro.get("sem_npu")
        or estado_reg.get("sem_npu")
        or (estado_reg.get("npu_xrt_disponivel") is False)
    )
    if sem_npu_efetivo and modo_eco:
        raise SystemExit(f"{molde['modelo']}: --eco-mode cannot be combined with --no-npu (GPU-only mode)")

    suportados = kv_caches_suportados(molde)
    if kv_cache not in ("bf16", "fp8"):
        raise ValueError(f"kv_cache must be 'bf16' or 'fp8', got {kv_cache!r}")
    motor_dll = str(pasta_pacote / NOME_DLL_MOTOR)
    argv = argv_combinacao(molde, vagas, contexto, pasta_pacote, dados_registro["contrato_carga"], motor_dll,
                           gdn_mxfp4, incluir_yarn=usar_yarn)
    motor_nativo = molde.get("motor_nativo")
    if sem_npu_efetivo:
        argv = [a for a in argv if not (a.startswith("prefill_NPU=") or a.startswith("prefill_NPU_"))]
        argv.append("prefill_NPU=nao")
    elif modo_eco:
        modelo_base_eco = molde.get("modelo_base", molde["modelo"])
        if modelo_base_eco not in ("qwen4-35b-a3b", "qwen3.8-flash-next", "mistral-5-nano", "muse-glimmer-1.5") or (
            gdn_mxfp4 == 0 and modelo_base_eco not in ("qwen4-35b-a3b", "muse-glimmer-1.5")
        ):
            raise SystemExit(
                f"{molde['modelo']}: --eco-mode requires qwen4-35b-a3b or muse-glimmer-1.5 (normal or --fast), or "
                "qwen3.8-flash-next / mistral-5-nano in --fast mode"
            )
        if motor_nativo == "mistral5":
            argv = [a for a in argv if not a.startswith("prefill_NPU_lookahead=")]
            argv.append("prefill_NPU_lookahead=maximo")
        elif motor_nativo == "glimmer15":
            argv = [a for a in argv if not a.startswith("eco_mode=")]
            argv.append("eco_mode=sim")
        else:
            argv = [a for a in argv if not a.startswith("prefill_NPU_moe_lotes=")]
            argv.append("prefill_NPU_moe_lotes=eco")
    if kv_cache not in suportados:
        raise SystemExit(
            f"{molde['modelo']}: this engine supports {', '.join(suportados).upper()} KV cache only "
            f"(pass --kv-cache {suportados[0]})"
        )
    if kv_cache == "fp8" and motor_nativo not in ("mistral5", "glimmer15"):
        tem_m8b = any(a == "prefill_M8B=sim" for a in argv)
        tem_draft_podado = any(a.startswith("draft_selecao=") for a in argv)
        if not tem_m8b or not tem_draft_podado:
            raise SystemExit(
                f"{molde['modelo']}: --kv-cache fp8 requires ArenaM8B (prefill_M8B=sim) and pruned draft head "
                "(draft_selecao) in the engine template"
            )
    lote_kv_paginas: int | None = None
    if kv_pool_tokens is not None:
        if motor_nativo == "mistral5":
            raise SystemExit(
                f"{molde['modelo']}: --kv-pool is not needed (Mistral 5 Nano allocates dedicated FP8 DSA KV per slot, "
                "5.73 KiB/token)"
            )
        if kv_pool_tokens <= 0 or (kv_pool_tokens % 16) != 0:
            raise SystemExit(f"--kv-pool must be a positive multiple of 16 tokens (got {kv_pool_tokens})")
        if kv_pool_tokens < contexto:
            raise SystemExit(
                f"{molde['modelo']}: --kv-pool ({kv_pool_tokens:,} tokens) must be at least the slot context "
                f"({contexto:,} tokens)"
            )
        lote_kv_paginas = kv_pool_tokens // 16
        if not (256 <= lote_kv_paginas <= 262143):
            raise SystemExit(f"--kv-pool must be between 4,096 and 4,194,288 tokens (got {kv_pool_tokens})")
    elif motor_nativo != "mistral5" and kv_cache == "fp8":
        kv_mod = molde.get("kv_modelo")
        if isinstance(kv_mod, dict) and kv_mod.get("pool_padrao_tokens_fp8"):
            padrao_tok = max(int(kv_mod["pool_padrao_tokens_fp8"]), int(contexto))
            if vagas * contexto > padrao_tok:
                lote_kv_paginas = padrao_tok // 16
    prog = molde["programas"][str(contexto)]
    yarn_fator = float(prog["yarn_fator"]) if prog.get("yarn_fator") else None
    if yarn_fator is not None and not usar_yarn:
        raise SystemExit(f"{molde['modelo']}: context {contexto} requires --yarn")
    sufixo_eco = "-eco" if modo_eco else ""
    sufixo_nonpu = "-nonpu" if sem_npu_efetivo else ""
    sufixo_kv = "-kvfp8" if kv_cache == "fp8" else ""
    sufixo_pool = f"-pool{lote_kv_paginas * 16 // 1024}k" if lote_kv_paginas is not None else ""
    sufixo_yarn = "-yarn" if yarn_fator is not None else ""
    sufixo_lazy = "-lazy" if kv_preguicoso else ""
    base = f"{molde['modelo']}-{modo}{sufixo_eco}{sufixo_nonpu}-{chave_combinacao(vagas, contexto)}{sufixo_kv}{sufixo_pool}{sufixo_yarn}{sufixo_lazy}"
    manifesto = pasta_motor / f"{base}-manifest.json"
    gravar_json(manifesto, {"versao": "manifesto-napkin-v1", "modelo": molde["modelo"], "vagas": vagas,
                            "contexto": contexto, "argumentos_HOST": argv})
    entrada = {"motor_dll": motor_dll, "manifesto_referencia": str(manifesto), **molde["lote"]}
    if sem_npu_efetivo:
        entrada["lote_rota"] = ROTA_LOTE_GPU
    if motor_nativo:
        entrada["motor_nativo"] = motor_nativo
    # Sem a opção, o motor do Glimmer sobe em FP8 e os do Qwen em BF16.
    if kv_cache == "fp8" or motor_nativo == "glimmer15":
        entrada["kv_cache"] = kv_cache
    if lote_kv_paginas is not None:
        entrada["lote_kv_paginas"] = lote_kv_paginas
    if yarn_fator is not None:
        entrada["yarn_fator"] = yarn_fator
    if kv_preguicoso:
        entrada["kv_preguicoso"] = 1
    if _deve_habilitar_dflash2_perfil(
        molde, dados_registro, vagas, contexto, kv_cache=kv_cache, kv_pool_tokens=kv_pool_tokens
    ):
        pesos_str = (dados_registro.get("contrato_carga") or {}).get("pesos")
        pasta_pesos_df2 = Path(pesos_str) if pesos_str else None
        caminho_df2, _, _ = resolver_pasta_dflash2(molde, pasta_pacote, pasta_pesos=pasta_pesos_df2)
        entrada["dflash2_pesos"] = str(caminho_df2)
    perfis = {str(vagas): entrada}
    conferir_perfis_vagas(perfis)
    configuracao = pasta_motor / f"{base}.json"
    gravar_json(configuracao, {
        "compartilhado": str(registro),
        "manifesto_referencia": str(manifesto),
        "motor_dll": motor_dll,
        "diretorio_trocas": str(pasta_motor / "trocas"),
        "liberar_apos_ocioso_s": OCIOSO_PADRAO_S,
        "intervalo_cessao_s": INTERVALO_CESSAO_PADRAO_S,
        "vagas": vagas,
        "perfis_vagas": perfis,
        **({"identificador_posse": identificador_posse} if identificador_posse is not None else {}),
    })
    (pasta_motor / "trocas").mkdir(parents=True, exist_ok=True)
    return configuracao
