"""Pacote do motor de um modelo: molde versionado, instalação conferida em `kernels\\<id>` e configuração do `serve`.

Responsabilidades:
- ler o molde versionado `models/engines/<id>.json`: o argv do motor sem caminhos (com marcadores), os perfis de 1, 2 e
  4 vagas, as opções do lote, a torre de visão, os metadados da NPU a reescrever e a lista dos artefatos com tamanho e
  SHA-256;
- instalar o pacote (`napkin package`): copiar os artefatos de uma pasta de origem para `kernels\\<id>`, conferindo o
  SHA-256 de cada um contra o molde, reescrever nos `.e3` da NPU os caminhos absolutos do `.xclbin` e das instruções
  para a pasta instalada e gerar a torre de visão a partir dos pesos;
- regravar a lista de artefatos do molde a partir de uma pasta de origem (`--record`, para quem gera o pacote);
- conferir um pacote instalado e montar, a partir do registro do residente, os manifestos e a configuração do motor
  real que o `napkin serve --model` passa ao servidor.

@package napkin.pacote
@llmdoc Marcadores do argv do molde: `{pacote}` (pasta `kernels\\<id>`), `{programas}` (pasta dos programas B1 do
        perfil), `{contexto}`, `{quente_linhas}`, `{gdn_mxfp4}` (o modo do residente vivo) e `{visao}` (a torre de
        visão); marcador desconhecido ou que sobra falha. O argv final começa pela DLL do motor (o residente troca o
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
import os
import re
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_MOLDES = RAIZ / "models" / "engines"
NOME_RECIBO = "package-receipt.json"
NOME_DLL_MOTOR = "napkin-engine.dll"
NOME_CODIGO_GPU = "napkin.hsaco"
PEDACO_COPIA = 16 << 20
OCIOSO_PADRAO_S = 900.0
INTERVALO_CESSAO_PADRAO_S = 5.0
MARCADORES = ("pacote", "programas", "contexto", "quente_linhas", "gdn_mxfp4", "visao")
LINHA_CAMINHO_E3 = re.compile(r'^(xclbin|instrucoes|IR_HOST) "((?:[^"\\]|\\.)*)"(.*)$')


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
    @throws SystemExit Sem molde para o modelo, ou molde de outro modelo, sem perfis ou com a versão desconhecida.
    @llmdoc Só a versão 1 existe.
    """
    caminho = caminho_molde(modelo_id)
    if not caminho.is_file():
        raise SystemExit(f"no engine package template for {modelo_id} ({caminho}): this model cannot be served yet")
    molde = json.loads(caminho.read_text(encoding="utf-8"))
    if molde.get("versao") != 1 or molde.get("modelo") != modelo_id or not molde.get("perfis"):
        raise SystemExit(f"invalid engine package template {caminho}")
    return molde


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
    with open(origem, "rb") as entrada, open(parcial, "wb") as saida:
        while bloco := entrada.read(PEDACO_COPIA):
            soma.update(bloco)
            saida.write(bloco)
    if soma.hexdigest() != esperado:
        parcial.unlink()
        raise SystemExit(f"{origem}: SHA-256 {soma.hexdigest()} does not match the template ({esperado})")
    os.replace(parcial, destino)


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
    @llmdoc Cada caminho vira `<pasta do .e3>\\<nome do .e3 sem extensão>\\<nome do binário>`, absoluto. Os tamanhos e
            SHA-256 declarados ficam como estão (são dos binários, que não mudam).
    """
    pasta_binarios = arquivo.with_suffix("")
    linhas = arquivo.read_text(encoding="utf-8").splitlines()
    trocadas = 0
    for i, linha in enumerate(linhas):
        achado = LINHA_CAMINHO_E3.match(linha)
        if not achado:
            continue
        nome = desescapar_quoted(achado.group(2)).replace("/", "\\").rsplit("\\", 1)[-1]
        novo = pasta_binarios / nome
        if not novo.is_file():
            raise SystemExit(f"{arquivo}: {novo} not found")
        linhas[i] = f'{achado.group(1)} "{escapar_quoted(str(novo))}"{achado.group(3)}'
        trocadas += 1
    if not trocadas:
        raise SystemExit(f"{arquivo}: no binary path found")
    arquivo.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def instalar_pacote(modelo_id: str, origem: Path, pasta_pacote: Path, pasta_pesos: Path) -> int:
    """Instala o pacote do motor de um modelo em `kernels\\<id>` a partir de uma pasta de origem.

    @param modelo_id Id do catálogo.
    @param origem Pasta com o leiaute do pacote.
    @param pasta_pacote Pasta `kernels\\<id>` (a do build do modelo).
    @param pasta_pesos Pasta dos pesos do modelo (para a torre de visão).
    @return int 0.
    @throws SystemExit Molde sem artefatos, artefato ausente na origem, SHA-256 diferente, `.e3` sem binário ou pesos
            ausentes para a torre de visão.
    @llmdoc Artefato já instalado com o mesmo tamanho e SHA-256 não é copiado de novo; o `.e3` é sempre recopiado e
            reescrito. A torre de visão só é gerada se faltar. O recibo `package-receipt.json` vai por último: sem ele,
            o pacote não conta como instalado.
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
        visao = pasta_pacote / molde["visao"]
        if not visao.is_file():
            from .converters import conversor_torre_visao
            if not (pasta_pesos / "config.json").is_file():
                raise SystemExit(f"weights of {modelo_id} not found in {pasta_pesos}: the vision tower is extracted "
                                 f"from them (download with 'napkin pull {modelo_id}')")
            print(f"Extracting the vision tower from {pasta_pesos} ...", flush=True)
            conversor_torre_visao.principal([str(pasta_pesos), str(visao.parent)])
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
    @llmdoc Confere existência e tamanho, sem recalcular SHA-256 (isso é feito na instalação).
    """
    faltas = [n for n in (NOME_DLL_MOTOR, NOME_CODIGO_GPU, NOME_RECIBO) if not (pasta_pacote / n).is_file()]
    reescrever = {e.replace("\\", "/") for e in molde.get("npu_e3", [])}
    for artefato in molde["artefatos"]:
        destino = pasta_pacote / artefato["caminho"]
        if not destino.is_file() or (artefato["caminho"] not in reescrever
                                     and destino.stat().st_size != artefato["bytes"]):
            faltas.append(artefato["caminho"])
    if molde.get("visao") and not (pasta_pacote / molde["visao"]).is_file():
        faltas.append(molde["visao"])
    return faltas


def argv_perfil(molde: dict, vagas: int, pasta_pacote: Path, contrato: dict, motor_dll: str, gdn_mxfp4: int) -> list:
    """Argv do motor de um perfil, com os marcadores do molde trocados.

    @param molde Molde do modelo.
    @param vagas 1, 2 ou 4.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param contrato `contrato_carga` do registro (`pesos`, `hsaco`).
    @param motor_dll DLL do motor (vai no argv[0]).
    @param gdn_mxfp4 Modo do residente vivo.
    @return list[str] Argv completo.
    @throws SystemExit Perfil inexistente no molde ou marcador desconhecido.
    """
    perfil = molde["perfis"].get(str(vagas))
    if perfil is None:
        raise SystemExit(f"--slots {vagas} is not available for {molde['modelo']} (available: "
                         f"{', '.join(sorted(molde['perfis']))})")
    valores = {"pacote": str(pasta_pacote), "programas": str(pasta_pacote / perfil["programas"]),
               "contexto": str(perfil["contexto"]), "quente_linhas": str(perfil["quente_linhas"]),
               "gdn_mxfp4": str(gdn_mxfp4), "visao": str(pasta_pacote / molde["visao"]) if molde.get("visao") else ""}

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
            *(trocar(a) for a in molde["argv"] + perfil.get("opcoes", []))]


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


def montar_configuracao(molde: dict, registro: Path, dados_registro: dict, vagas: int, pasta_pacote: Path,
                        pasta_motor: Path, gdn_mxfp4: int, modo: str) -> Path:
    """Monta o manifesto do perfil e a configuração do motor real para o residente vivo.

    @param molde Molde do modelo.
    @param registro Caminho do `compartilhado.json`.
    @param dados_registro Conteúdo do registro.
    @param vagas 1, 2 ou 4.
    @param pasta_pacote Pasta `kernels\\<id>`.
    @param pasta_motor Pasta `dados\\motor` (manifestos, configuração e trocas).
    @param gdn_mxfp4 Modo do residente vivo.
    @param modo "fast" ou "normal" (só no nome dos arquivos).
    @return Path A configuração (`<id>-<modo>-b<N>.json`), conferida por `conferir_perfis_vagas`.
    @throws SystemExit Perfil inexistente ou marcador desconhecido; ValueError perfil recusado pelo servidor.
    @llmdoc O manifesto do perfil serve também ao topo da configuração (o servidor confere o topo como uma vaga e usa o
            perfil do lote na troca). O perfil de 1 vaga leva o DFlash2 quando o molde o traz; os de 2 e 4, os
            programas do lote.
    """
    from .server.motor.real import conferir_perfis_vagas

    motor_dll = str(pasta_pacote / NOME_DLL_MOTOR)
    argv = argv_perfil(molde, vagas, pasta_pacote, dados_registro["contrato_carga"], motor_dll, gdn_mxfp4)
    perfil = molde["perfis"][str(vagas)]
    base = f"{molde['modelo']}-{modo}-b{vagas}"
    manifesto = pasta_motor / f"{base}-manifest.json"
    gravar_json(manifesto, {"versao": "manifesto-napkin-v1", "modelo": molde["modelo"], "vagas": vagas,
                            "contexto": perfil["contexto"], "argumentos_HOST": argv})
    entrada = {"motor_dll": motor_dll, "manifesto_referencia": str(manifesto), **molde["lote"]}
    if perfil.get("programas_lote"):
        entrada["lote_programas"] = str(pasta_pacote / perfil["programas_lote"])
    if perfil.get("dflash2"):
        entrada["dflash2_pesos"] = str(pasta_pacote / perfil["dflash2"])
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
