"""Pacote do motor de um modelo: molde versionado, instalação conferida em `kernels\\<id>` e configuração do `serve`.

Responsabilidades:
- ler o molde versionado `models/engines/<id>.json`: o argv do motor sem caminhos (com marcadores), os conjuntos de
  programas por contexto (B1 e, quando existe, o de lote), as opções por número de vagas, a memória medida de cada
  combinação, as opções do lote, a torre de visão, os metadados da NPU a reescrever e a lista dos artefatos com
  tamanho e SHA-256;
- montar as combinações (vagas, contexto) que os programas instalados permitem e escolher a pedida (ou a de maior
  contexto) recusando, com o motivo, a que não tem programa, não foi medida ou não cabe na memória livre da GPU e da
  RAM desta máquina;
- instalar o pacote (`napkin package`): copiar os artefatos de uma pasta de origem para `kernels\\<id>`, conferindo o
  SHA-256 de cada um contra o molde, reescrever nos `.e3` da NPU os caminhos absolutos do `.xclbin` e das instruções
  para a pasta instalada e instalar a torre de visão (extraindo dos pesos locais em checkpoints completos como o
  Flash-Next, ou copiando de `weights\\<id>\\vision` / baixando em streaming via `conversor_qwen4.py` em modelos
  com conversor streaming como o Qwen4-35B-A3B);
- regravar a lista de artefatos do molde a partir de uma pasta de origem (`--record`, para quem gera o pacote);
- conferir um pacote instalado e montar, a partir do registro do residente, os manifestos e a configuração do motor
  real que o `napkin serve --model` passa ao servidor.

@package napkin.pacote
@llmdoc Marcadores do argv do molde: `{pacote}` (pasta `kernels\\<id>`), `{programas}` (pasta dos programas B1 do
        contexto), `{contexto}`, `{quente_linhas}` (as linhas do Engram com que os programas daquele contexto foram
        gerados), `{gdn_mxfp4}` (o modo do residente vivo) e `{visao}` (a torre de visão); marcador desconhecido ou
        que sobra falha. Uma vaga usa só os programas B1 do contexto; 2 e 4 vagas exigem também os de lote (que trazem
        os subconjuntos j2, j3 e j4). A memória de cada combinação (`memoria["<N>x<T>"]`, em GiB) é o quanto o motor
        tomou da GPU (memória livre no início do motor menos a mínima durante a troca) e da RAM do processo do
        residente, medida na GPU; a escolha exige essa memória livre mais MARGEM_MEMORIA_GIB, com a livre da GPU lida
        do registro (o residente logo depois de pronto) e a da RAM lida do Windows na hora. Só as combinações medidas
        são oferecidas (`combinacoes_medidas`): a que não coube na máquina de medição fica fora de `memoria`. Uma
        troca que falha por falta de memória contamina o residente, que só sai pelo `napkin resident --stop`. O argv
        final começa pela DLL do motor (o residente troca o
        argv[0] pela DLL), o `napkin.hsaco` e o `pesos=` com o texto exato do `contrato_carga` do registro, porque o
        residente compara esses caminhos pelo texto. Os `.e3` são conferidos pelo SHA-256 da forma distribuída e só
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
import urllib.error
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "models" / "catalog.json"
PASTA_MOLDES = RAIZ / "models" / "engines"
NOME_RECIBO = "package-receipt.json"
NOME_DLL_MOTOR = "napkin-engine.dll"
NOME_CODIGO_GPU = "napkin.hsaco"
SUBPASTA_VISAO_PESOS = "vision"
NOME_SHARD_VISAO = "torre_visao.safetensors"
NOME_RECIBO_VISAO = "torre_visao.json"
PREFIXO_VISUAL = "model.visual."
TENSORES_TORRE_VISAO_ESPERADOS = 333
PEDACO_COPIA = 16 << 20
OCIOSO_PADRAO_S = 900.0
INTERVALO_CESSAO_PADRAO_S = 5.0
MARCADORES = ("pacote", "programas", "contexto", "quente_linhas", "gdn_mxfp4", "visao")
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


def validar_shard_visao(caminho: Path) -> tuple[bool, str]:
    """Valida o cabeçalho e o tamanho exato de `torre_visao.safetensors` em modo somente-leitura.

    @param caminho Caminho do arquivo `torre_visao.safetensors`.
    @return tuple[bool, str] `(True, "")` quando válido; `(False, motivo)` quando ausente, truncado ou inválido.
    @llmdoc Lê apenas o prefixo de cabeçalho safetensors (< 1 ms, sem NumPy/PyTorch), exigindo os 333 tensores
            `model.visual.*` em BF16 empacotados de forma contígua e batendo com o tamanho real do arquivo.
    """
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
    if len(tensores) != TENSORES_TORRE_VISAO_ESPERADOS:
        return False, f"expected {TENSORES_TORRE_VISAO_ESPERADOS} vision tensors, found {len(tensores)}"
    intervalos: list[tuple[int, int]] = []
    for nome, entrada in tensores:
        if not isinstance(nome, str) or not nome.startswith(PREFIXO_VISUAL):
            return False, f"unexpected non-visual tensor {nome!r}"
        if not isinstance(entrada, dict) or entrada.get("dtype") != "BF16":
            return False, f"{nome}: expected BF16 dtype"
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
        esperado = 2 * math.prod(forma)
        if fim - ini != esperado:
            return False, f"{nome}: byte span {fim - ini} does not match BF16 shape {forma} ({esperado})"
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


def _garantir_torre_visao(modelo_id: str, visao: Path, pasta_pesos: Path, modelo: dict | None = None) -> None:
    """Garante `torre_visao.safetensors` válido em `visao` para o pacote instalado.

    @param modelo_id Id do modelo no catálogo.
    @param visao Caminho final esperado (`kernels\\<id>\\vision\\torre_visao.safetensors`).
    @param pasta_pesos Pasta de pesos do modelo (`weights\\<id>`).
    @param modelo Entrada do catálogo (opcional; lida de `models/catalog.json` quando omitida).
    @return None
    @throws SystemExit Nome de arquivo inesperado, conversor desconhecido, shard local corrompido, pesos locais
            ausentes (checkpoint completo), dependência `numpy` ausente ou falha de rede/disco na extração streaming.
    @llmdoc Se `visao` já existe e passa em `validar_shard_visao`, não refaz nada. Em modelos com `converter`
            streaming (`qwen4_mxfp4_plefp8`), reutiliza primeiro `weights\\<id>\\vision\\torre_visao.safetensors`
            (cópia atômica offline, quando baixado no `napkin pull`) e, se ausente, extrai apenas os ~852 MiB da torre
            diretamente do Hugging Face via `conversor_qwen4.extrair_torre_visao_qwen4`. Em checkpoints completos sem
            `converter` (ex.: Flash-Next), extrai dos shards locais via `conversor_torre_visao`.
    """
    if visao.name != NOME_SHARD_VISAO:
        raise SystemExit(f"vision path {visao} must end with {NOME_SHARD_VISAO}")
    if visao.is_file():
        ok, _ = validar_shard_visao(visao)
        if ok:
            return
    if modelo is None:
        modelo = _modelo_do_catalogo(modelo_id)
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
        conversor_torre_visao.principal([str(pasta_pesos), str(visao.parent)])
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


def combinacoes(molde: dict) -> list[tuple[int, int]]:
    """Combinações (vagas, contexto) que os programas do molde permitem.

    @param molde Molde do modelo.
    @return list[tuple[int, int]] Pares em ordem de vagas e, dentro delas, de contexto decrescente.
    @llmdoc Uma vaga: todo contexto com programas B1. 2 e 4 vagas: todo contexto com programas B1 e de lote.
    """
    pares = []
    for vagas in sorted(int(v) for v in molde["opcoes_por_vagas"]):
        for contexto in sorted((int(c) for c in molde["programas"]), reverse=True):
            if vagas == 1 or molde["programas"][str(contexto)].get("lote"):
                pares.append((vagas, contexto))
    return pares


def combinacoes_medidas(molde: dict) -> list[tuple[int, int]]:
    """Combinações oferecidas pelo `serve`: as que os programas permitem e que têm a memória medida no molde.

    @param molde Molde do modelo.
    @return list[tuple[int, int]] Pares na ordem de `combinacoes`.
    @llmdoc Combinação que não coube na máquina de medição não entra em `memoria` e por isso não é oferecida, mesmo
            com programas instalados; só `--no-memory-check` a alcança (quem mede uma combinação nova).
    """
    medidas = molde.get("memoria", {})
    return [(v, c) for v, c in combinacoes(molde) if chave_combinacao(v, c) in medidas]


def chave_combinacao(vagas: int, contexto: int) -> str:
    """Chave de uma combinação no molde (`<vagas>x<contexto>`).

    @param vagas Vagas.
    @param contexto Tokens por vaga.
    @return str Chave.
    """
    return f"{vagas}x{contexto}"


def memoria_host_livre() -> int:
    """RAM física disponível agora no Windows.

    @return int Bytes (`ullAvailPhys` do GlobalMemoryStatusEx).
    @throws OSError Se a consulta falhar.
    """
    import ctypes

    class EstadoMemoria(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    estado = EstadoMemoria()
    estado.dwLength = ctypes.sizeof(EstadoMemoria)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(estado.ullAvailPhys)


def escolher_combinacao(molde: dict, vagas_pedidas: int | None, contexto_pedido: int | None, livre_gpu: int,
                        livre_host: int) -> tuple[int, int]:
    """Escolhe a combinação (vagas, contexto) a servir, recusando a que não existe ou não cabe.

    @param molde Molde do modelo.
    @param vagas_pedidas `--slots`, ou None para as vagas padrão do molde.
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe com essas vagas.
    @param livre_gpu Memória livre da GPU com o residente pronto, em bytes.
    @param livre_host RAM física disponível agora, em bytes.
    @return tuple[int, int] Vagas e contexto.
    @throws SystemExit Combinação não oferecida (com a lista das oferecidas) ou que não cabe (com a memória exigida e a
            livre); sem contexto pedido, nenhuma das combinações daquelas vagas cabe.
    """
    vagas = vagas_pedidas if vagas_pedidas is not None else molde["vagas_padrao"]
    existentes = combinacoes_medidas(molde)
    lista = ", ".join(f"{v}x{c}" for v, c in existentes)
    candidatas = [(v, c) for v, c in existentes if v == vagas and (contexto_pedido is None or c == contexto_pedido)]
    if not candidatas:
        pedido = f"{vagas} slot(s) of {contexto_pedido} tokens" if contexto_pedido else f"{vagas} slot(s)"
        raise SystemExit(f"{molde['modelo']} does not offer {pedido}; available slots x context: {lista}")
    motivos = []
    for v, c in candidatas:
        medida = molde["memoria"][chave_combinacao(v, c)]
        exige_gpu = (medida["gpu_gib"] + MARGEM_MEMORIA_GIB) * GIB
        exige_host = (medida["host_gib"] + MARGEM_MEMORIA_GIB) * GIB
        if livre_gpu < exige_gpu:
            motivos.append(f"{v}x{c}: needs {exige_gpu / GIB:.1f} GiB of free GPU memory with the weights loaded, "
                           f"this machine has {livre_gpu / GIB:.1f} GiB")
        elif livre_host < exige_host:
            motivos.append(f"{v}x{c}: needs {exige_host / GIB:.1f} GiB of free RAM, this machine has "
                           f"{livre_host / GIB:.1f} GiB available now")
        else:
            return v, c
    raise SystemExit(f"{molde['modelo']}: no slots x context fits this machine ({'; '.join(motivos)}). Choose "
                     f"another with --slots and --context (available: {lista})")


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
    @param origem Pasta com o leiaute do pacote (`programs\\`, `npu\\`, `draft-selection\\`, `dflash2\\`).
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
                    modelo: dict | None = None) -> int:
    """Instala o pacote do motor de um modelo em `kernels\\<id>` a partir de uma pasta de origem.

    @param modelo_id Id do catálogo.
    @param origem Pasta com o leiaute do pacote.
    @param pasta_pacote Pasta `kernels\\<id>` (a do build do modelo).
    @param pasta_pesos Pasta dos pesos do modelo (para a torre de visão).
    @param modelo Entrada do catálogo do modelo (opcional; lida de `models/catalog.json` quando omitida).
    @return int 0.
    @throws SystemExit Molde sem artefatos, artefato ausente na origem, SHA-256 diferente, `.e3` sem binário ou falha
            ao garantir a torre de visão.
    @llmdoc Artefato já instalado com o mesmo tamanho e SHA-256 não é copiado de novo; o `.e3` é sempre recopiado e
            reescrito. A torre de visão só é gerada ou copiada se faltar ou falhar na validação de cabeçalho. O recibo
            `package-receipt.json` vai por último: sem ele, o pacote não conta como instalado.
    """
    molde = carregar_molde(modelo_id)
    artefatos = molde["artefatos"]
    if not artefatos:
        raise SystemExit(f"the template of {modelo_id} lists no artifacts: record them first with --record")
    faltam = [a["caminho"] for a in artefatos if not (origem / a["caminho"]).is_file()]
    if faltam:
        raise SystemExit(f"{len(faltam)} artifacts missing in {origem}, e.g. {faltam[0]}")
    recibo = pasta_pacote / NOME_RECIBO
    recibo.unlink(missing_ok=True)
    reescrever = {e.replace("\\", "/") for e in molde.get("npu_e3", [])}
    total = sum(a["bytes"] for a in artefatos)
    feito = 0
    for artefato in artefatos:
        destino = pasta_pacote / artefato["caminho"]
        pronto = (artefato["caminho"] not in reescrever and destino.is_file()
                  and destino.stat().st_size == artefato["bytes"] and sha256_arquivo(destino) == artefato["sha256"])
        if not pronto:
            copiar_conferindo(origem / artefato["caminho"], destino, artefato["sha256"])
        feito += artefato["bytes"]
        print(f"\r  {feito / 1e9:6.2f} / {total / 1e9:.2f} GB  {artefato['caminho'][:60]:<60}", end="", flush=True)
    print(flush=True)
    for e3 in sorted(reescrever):
        reescrever_e3(pasta_pacote / e3)
    if molde.get("visao"):
        visao = _caminho_relativo(pasta_pacote, molde["visao"])
        _garantir_torre_visao(modelo_id, visao, pasta_pesos, modelo=modelo)
    conteudo = {"modelo": modelo_id, "versao_molde": molde["versao"], "artefatos": len(artefatos), "bytes": total,
                "origem": str(origem), "instalado_em": datetime.datetime.now().isoformat(timespec="seconds")}
    recibo.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Engine package of {modelo_id} installed in {pasta_pacote} ({len(artefatos)} artifacts, "
          f"{total / 1e9:.2f} GB)", flush=True)
    return 0


def conferir_pacote(molde: dict, pasta_pacote: Path) -> list[str]:
    """Diz o que falta num pacote instalado.

    @param molde Molde do modelo.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @return list[str] Faltas (vazia = pronto): DLL e objeto de código do build, recibo, artefatos e torre de visão.
    @llmdoc Confere existência e tamanho dos artefatos (SHA-256 é conferido na instalação) e valida o cabeçalho e o
            tamanho exato de `torre_visao.safetensors` quando o molde declara `visao`.
    """
    faltas = [n for n in (NOME_DLL_MOTOR, NOME_CODIGO_GPU, NOME_RECIBO) if not (pasta_pacote / n).is_file()]
    reescrever = {e.replace("\\", "/") for e in molde.get("npu_e3", [])}
    for artefato in molde["artefatos"]:
        destino = pasta_pacote / artefato["caminho"]
        if not destino.is_file() or (artefato["caminho"] not in reescrever
                                     and destino.stat().st_size != artefato["bytes"]):
            faltas.append(artefato["caminho"])
    if molde.get("visao"):
        visao = _caminho_relativo(pasta_pacote, molde["visao"])
        ok, _ = validar_shard_visao(visao)
        if not ok:
            faltas.append(molde["visao"])
    return faltas


def argv_combinacao(molde: dict, vagas: int, contexto: int, pasta_pacote: Path, contrato: dict, motor_dll: str,
                    gdn_mxfp4: int) -> list:
    """Argv do motor de uma combinação (vagas, contexto), com os marcadores do molde trocados.

    @param molde Molde do modelo.
    @param vagas 1, 2 ou 4.
    @param contexto Tokens por vaga (uma chave de `programas`).
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param contrato `contrato_carga` do registro (`pesos`, `hsaco`).
    @param motor_dll DLL do motor (vai no argv[0]).
    @param gdn_mxfp4 Modo do residente vivo.
    @return list[str] Argv completo.
    @throws SystemExit Combinação fora de `combinacoes` ou marcador desconhecido.
    """
    if (vagas, contexto) not in combinacoes(molde):
        raise SystemExit(f"{molde['modelo']} has no engine programs for {vagas}x{contexto}")
    programas = molde["programas"][str(contexto)]
    valores = {"pacote": str(pasta_pacote), "programas": str(_caminho_relativo(pasta_pacote, programas["b1"])),
               "contexto": str(contexto), "quente_linhas": str(programas["quente_linhas"]),
               "gdn_mxfp4": str(gdn_mxfp4),
               "visao": str(_caminho_relativo(pasta_pacote, molde["visao"])) if molde.get("visao") else ""}

    def trocar(texto: str) -> str:
        def valor(achado: re.Match) -> str:
            if achado.group(1) not in MARCADORES or not valores[achado.group(1)]:
                raise SystemExit(f"unknown placeholder {achado.group(0)} in the template of {molde['modelo']}")
            return valores[achado.group(1)]
        trocado = re.sub(r"\{([a-z0-9_]+)\}", valor, texto)
        if "{" in trocado or "}" in trocado:
            raise SystemExit(f"malformed placeholder in {texto!r} of the template of {molde['modelo']}")
        return trocado

    return [motor_dll, contrato["hsaco"], f"pesos={contrato['pesos']}",
            *(trocar(a) for a in molde["argv"] + molde["opcoes_por_vagas"][str(vagas)])]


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


def montar_configuracao(molde: dict, registro: Path, dados_registro: dict, vagas: int, contexto: int,
                        pasta_pacote: Path, pasta_motor: Path, gdn_mxfp4: int, modo: str,
                        kv_cache: str = "bf16") -> Path:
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
    @return Path A configuração (`<id>-<modo>-<N>x<T>.json`), conferida por `conferir_perfis_vagas`.
    @throws SystemExit Combinação inexistente ou marcador desconhecido; ValueError perfil recusado pelo servidor.
    @llmdoc O manifesto serve também ao topo da configuração (o servidor confere o topo como uma vaga e usa o perfil
            do lote na troca). Uma vaga leva o DFlash2 quando o molde o traz; 2 e 4, os programas de lote do contexto.
            Com `kv_cache="fp8"`, injeta `"kv_cache": "fp8"` no perfil do lote e sufixa `-kvfp8` no nome dos arquivos.
    """
    from .server.motor.real import conferir_perfis_vagas

    if kv_cache not in ("bf16", "fp8"):
        raise ValueError(f"kv_cache must be 'bf16' or 'fp8', got {kv_cache!r}")
    motor_dll = str(pasta_pacote / NOME_DLL_MOTOR)
    argv = argv_combinacao(molde, vagas, contexto, pasta_pacote, dados_registro["contrato_carga"], motor_dll,
                           gdn_mxfp4)
    if kv_cache == "fp8":
        tem_m8b = any(a == "prefill_M8B=sim" for a in argv)
        tem_draft_podado = (any(a.startswith("programa_draft3=") for a in argv)
                            and any(a.startswith("draft_selecao=") for a in argv))
        if not tem_m8b or not tem_draft_podado:
            raise SystemExit(
                f"{molde['modelo']}: --kv-cache fp8 requires ArenaM8B (prefill_M8B=sim) and pruned draft head "
                "(programa_draft3 + draft_selecao) in the engine template"
            )
    sufixo_kv = "-kvfp8" if kv_cache == "fp8" else ""
    base = f"{molde['modelo']}-{modo}-{chave_combinacao(vagas, contexto)}{sufixo_kv}"
    manifesto = pasta_motor / f"{base}-manifest.json"
    gravar_json(manifesto, {"versao": "manifesto-napkin-v1", "modelo": molde["modelo"], "vagas": vagas,
                            "contexto": contexto, "argumentos_HOST": argv})
    entrada = {"motor_dll": motor_dll, "manifesto_referencia": str(manifesto), **molde["lote"]}
    if kv_cache == "fp8":
        entrada["kv_cache"] = "fp8"
    if vagas > 1:
        entrada["lote_programas"] = str(_caminho_relativo(pasta_pacote, molde["programas"][str(contexto)]["lote"]))
    elif molde.get("dflash2"):
        entrada["dflash2_pesos"] = str(_caminho_relativo(pasta_pacote, molde["dflash2"]))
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
    })
    (pasta_motor / "trocas").mkdir(parents=True, exist_ok=True)
    return configuracao
