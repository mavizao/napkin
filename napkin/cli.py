"""Linha de comando do NAPKIN: conferir a máquina, baixar modelos, instalar o build do motor, rodar o residente e servir.

Responsabilidades:
- `doctor`: conferir o sistema, GPU e driver, NPU e driver, memória (a divisão da GPU e a RAM física contra a
  exigência de cada modelo do catálogo, ou do modelo pedido em `--model`), energia, arquivo de paginação, disco,
  Python e ROCm SDK e as ferramentas do `build` (só aviso), dizendo o que ajustar em cada item fora do esperado;
- `pull`: ler `models/catalog.json`, cruzar a exigência de memória medida de cada modelo com a memória da GPU,
  a RAM física e o disco livre, propor o maior modelo que cabe e baixar os pesos do Hugging Face com retomada para
  `weights/<id>`, já no formato que o motor carrega (`--recommend-only` só mostra a tabela e a recomendação, para o
  instalador); modelos com bloco `converter` (ex.: `qwen4-35b-a3b`) são convertidos em streaming na hora do download
  sem PyTorch (`conversor_qwen4.py`, só NumPy), extraindo também a torre de visão em `weights/<id>/vision` quando o
  molde `models/engines/<id>.json` declara `visao`;
- `import`: converter uma variante de um modelo do catálogo (safetensors ou GGUF, local ou da web) para o formato do motor
  em `weights/<id da variante>`, registrada pelo `napkin-import.json` da pasta (módulos `importar` e `variantes`);
- `build`: compilar o motor de um modelo e instalar a saída em `kernels/<id>` (módulo `build`);
- `package`: instalar em `kernels/<id>` o pacote do motor (NPU, seleção do draft, DFlash2 e torre de visão)
  a partir de uma pasta de origem, conferido contra o molde `models/engines/<id>.json` (módulo `pacote`);
- `resident`: achar sozinho o modelo, a pasta de pesos (`weights/<id>`) e a pasta do build (`kernels/<id>`), conferir
  que estão completas, subir o residente dos pesos (módulo `residente`) com `manter_vivo` e Delta-E8M0, gravar o
  registro da carga em `dados/residente/compartilhado.json` e deixá-lo em segundo plano (`--stop` descarrega,
  `--foreground` mantém até o Ctrl+C), com `--weights` e `--kernels` só para sobrescrever;
- `serve --model`: montar a configuração do motor real a partir do registro do residente vivo, do molde e do
  catálogo (`dados/motor`), com o modo lido do residente e as vagas de `--slots`;
- `resident` e `serve`: montar o argv interno do residente dos pesos (`argv_residente`) e do servidor HTTP (pela
  tabela `TRADUCOES_SERVIDOR`), e executar o processo (ou só mostrar o argv com `--dry-run`).

@package napkin
@llmdoc Roda no Windows e no Linux. Lê o sistema por PowerShell/CIM ou `/proc` e `/sys`, sem alterar nada; as versões de driver
        conferidas são as mínimas testadas num Ryzen AI Max+ 395 com 128 GB. Textos para a pessoa e opções da CLI em
        inglês; identificadores em português. A CLI pública aceita só as opções declaradas: grafia interna,
        abreviação, opção repetida ou desconhecida falham no argparse (código 2). Pasta padrão sem pesos ou sem o
        build nunca vira valor padrão silencioso: falha dizendo onde procurou e qual opção passar.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib.util
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import variantes
from .plataforma import eh_windows, memoria_host_livre, memoria_host_total_gb, nomes_artefatos_build

RAIZ = Path(__file__).resolve().parent.parent
"""Pasta do NAPKIN (onde o repositório foi clonado)."""

CATALOGO = RAIZ / "models" / "catalog.json"
"""Catálogo de modelos suportados."""

PASTA_PESOS_PADRAO = RAIZ / "weights"
"""Raiz padrão dos pesos (fora do Git): o `pull` grava cada modelo em `weights/<id>` e o `resident` procura lá."""

CAMINHO_CONFIG_LOCAL = RAIZ / "dados" / "config.json"
"""Arquivo JSON local de preferências do usuário (fora do Git, em `/dados/`; imune a `git pull`)."""

VARIAVEL_PESOS_DIR = "NAPKIN_WEIGHTS_DIR"
"""Variável de ambiente opcional que sobrescreve a pasta raiz de pesos (`weights_dir`)."""

TENSORES_MISTRAL5_OBRIGATORIOS = (
    "tok_embeddings.weight",
    "layers.0.attention.wq.weight",
    "mtp_linear.weight",
)
"""Tensores mínimos esperados em `consolidated.safetensors.index.json` de um checkpoint Mistral 5 Nano."""

PASTA_KERNELS_PADRAO = RAIZ / "kernels"
"""Raiz das fontes do motor e dos builds (`kernels/<id>`, fora do Git): o `build` grava cada modelo em `kernels/<id>`
e o `resident` procura lá. O build é por modelo (objeto de código, DLL e residente compilados com as dimensões dele),
por isso os três ficam juntos na pasta do modelo."""

NOME_DLL_MOTOR, NOME_EXECUTAVEL_RESIDENTE = nomes_artefatos_build()
"""Nomes públicos dos artefatos de build em `kernels/<id>` para o SO atual."""

PASTA_DADOS_RESIDENTE = RAIZ / "dados" / "residente"
"""Pasta do registro da carga (`compartilhado.json`) e dos logs de `napkin resident` (fora do Git)."""

PASTA_DADOS_DOWNLOADS = RAIZ / "dados" / "downloads"
"""Pasta dos temporários do download do pacote do motor (`dados/downloads/<id>`, fora do Git)."""

PASTA_DADOS_MOTOR = RAIZ / "dados" / "motor"
"""Pasta dos manifestos, das configurações e das trocas que o `serve --model` gera (fora do Git)."""

TENSORES_FORMATO_MOTOR = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
)
"""Tensor que o índice dos safetensors precisa ter no formato que o motor Qwen carrega: a escala FP8 única da tabela
n-gram (presente no Flash-Next PLEFP8 e no Qwen4 convertido tanto em v1 com shared_expert MXFP4 quanto em v2 com
shared_expert BF16; ausente nos checkpoints crus não convertidos)."""

PASTA_SERVIDOR = RAIZ
"""Pasta do pacote público que contém o módulo do servidor HTTP (diretório de trabalho do `serve`)."""

MODULO_SERVIDOR = "napkin.server"
PACOTE_SERVIDOR = "llm_http_server"
"""Módulo Python do servidor HTTP, executado com `python -m`."""

BUILD_WINDOWS_MINIMO = 22000
"""Primeiro build do Windows 11; abaixo dele é Windows 10, que o NAPKIN não suporta."""

DRIVER_GPU_TESTADO = (32, 0, 32029, 2010)
"""Versão mínima testada do driver de vídeo da AMD (Radeon 8060S)."""

DRIVER_NPU_TESTADO = (32, 0, 20102, 4480)
"""Versão mínima testada do driver da NPU da AMD."""

FIRMWARE_NPU_LINUX_TESTADO = (1, 1, 2, 64)
"""Versão mínima testada do firmware da NPU no Linux (`17f0_10`/`17f0_11`/`17f0_20`); com o 1.0.0.166 os lotes falham."""

LIMITE_POTENCIA_W = 85
"""Limite de potência (SPL, sPPT e fPPT) em que os números do README foram medidos no Strix Halo."""

PLANO_ALTO_DESEMPENHO = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
"""GUID do plano de energia "High performance" do Windows."""

GUID_SUB_PROCESSADOR_WIN = "54533251-82be-4824-96c1-47b60b740d00"
"""GUID do subgrupo `SUB_PROCESSOR` no `powercfg` do Windows."""

GUID_CPU_MIN_WIN = "893dee8e-2bef-41e0-89c6-b55d0929964c"
"""GUID de `PROCTHROTTLEMIN` (estado mínimo de desempenho do processador em `%`)."""

GUID_CPU_MAX_WIN = "bc5038f7-23e0-4960-96da-33abaf5935ec"
"""GUID de `PROCTHROTTLEMAX` (estado máximo de desempenho do processador em `%`)."""

GUID_CPU_FREQ_MAX_WIN = "75b0ae3f-bce0-45a7-8c89-c9611c25e100"
"""GUID de `PROCFREQMAX` (teto de frequência do processador em `MHz`; `0` = sem corte)."""

CPU_MIN_RECOMENDADO_PCT = 5
"""Piso máximo recomendado de `PROCTHROTTLEMIN` (`<= 5%`) para liberar Watts dos núcleos ociosos à GPU/NPU."""

CPU_MAX_RECOMENDADO_PCT = 100
"""Teto recomendado de `PROCTHROTTLEMAX` (`100%`) para não frear o despacho HIP/XRT na thread ativa."""

PAGINACAO_MINIMA_GB = 64
"""Arquivo de paginação mínimo recomendado para carregar os pesos sem falha."""

CHAVE_CLASSE_VIDEO = r"HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
"""Chave de classe do registro contendo as subchaves `0000`, `0001`, ... dos adaptadores de vídeo no Windows."""

ALVOS_KFD_SUPORTADOS: dict[str, tuple[str, str]] = {
    "110501": ("gfx1151", "AMD gfx1151 (Strix Halo — Radeon 8060S/8050S/8040S)"),
    "110500": ("gfx1150", "AMD gfx1150 (Strix Point — Radeon 890M/880M)"),
    "110502": ("gfx1152", "AMD gfx1152 (Krackan Point — Radeon 860M/840M)"),
}
"""Versões `gfx_target_version` aceitas na topologia KFD do Linux (`(alvo_hip, descricao)`)."""

GPUS_WINDOWS_SUPORTADAS: tuple[tuple[str, str], ...] = (
    ("8060S", "gfx1151"),
    ("8050S", "gfx1151"),
    ("8040S", "gfx1151"),
    ("890M", "gfx1150"),
    ("880M", "gfx1150"),
    ("860M", "gfx1152"),
    ("840M", "gfx1152"),
)
"""Substrings aceitas em `Win32_VideoController.Name` no Windows e seus respectivos alvos HIP (fallback após PCI ID)."""

IDS_PCI_GPUS_WINDOWS: tuple[tuple[str, str], ...] = (
    ("VEN_1002&DEV_1586", "gfx1151"),
    ("VEN_1002&DEV_150E", "gfx1150"),
    ("VEN_1002&DEV_1114", "gfx1152"),
)
"""Identificadores PCI (`PNPDeviceID` / `MatchingDeviceId`) das iGPUs RDNA 3.5 no Windows (`gfx1151`/`gfx1150`/`gfx1152`)."""

ID_PCI_NPU_WINDOWS = "VEN_1022&DEV_17F0"
"""Identificador PCI da NPU AMD XDNA 2 na família Ryzen AI 300 / Ryzen AI Max (`Win32_PnPSignedDriver.DeviceID`)."""


def alvo_gpu_windows_item(item: dict) -> str | None:
    """Resolve o alvo HIP RDNA 3.5 (`gfx1151`/`gfx1150`/`gfx1152`) de um adaptador Windows priorizando o PCI ID.

    @param item Dicionário WMI/registro contendo `PNPDeviceID`/`DeviceID`/`MatchingDeviceId` e/ou `Name`/`DriverDesc`.
    @return str | None Alvo HIP (`'gfx1151'`, `'gfx1150'` ou `'gfx1152'`), ou `None` quando não é uma APU RDNA 3.5.
    @llmdoc Verifica `IDS_PCI_GPUS_WINDOWS` antes do fallback por substring `GPUS_WINDOWS_SUPORTADAS`, reconhecendo
            corretamente notebooks OEM que reportam nome genérico `"AMD Radeon(TM) Graphics"`.
    """
    if not isinstance(item, dict):
        return None
    for campo_pci in ("PNPDeviceID", "DeviceID", "MatchingDeviceId"):
        texto_pci = str(item.get(campo_pci) or "").upper()
        if texto_pci:
            for marcador_pci, alvo in IDS_PCI_GPUS_WINDOWS:
                if marcador_pci in texto_pci:
                    return alvo
    for campo_nome in ("Name", "DriverDesc"):
        texto_nome = str(item.get(campo_nome) or "")
        if texto_nome:
            for marcador_nome, alvo in GPUS_WINDOWS_SUPORTADAS:
                if marcador_nome in texto_nome:
                    return alvo
    return None


TODOS_MODELOS = "all"
"""Argumento de `napkin pull` que baixa todos os modelos que cabem."""

DISCO_VISAO_GB = 3
"""Espaço livre mínimo (em GB) verificado no `pull` quando só a torre de visão Qwen falta baixar (~0,85 GiB do shard +
piso de segurança de 2,0 GiB exigido por `extrair_torre_visao_qwen4`)."""

TAMANHO_VISAO_GB = 1
"""Tamanho aproximado de download da torre de visão Qwen (~852 MiB), exibido no menu do `pull`."""

DISCO_VISAO_GLIMMER15_GB = 3
"""Espaço livre mínimo (em GB) verificado no `pull` quando só o shard visual `ViT-G/14` (`~1,54 GiB`) do Muse Glimmer 1.5 falta baixar."""

TAMANHO_VISAO_GLIMMER15_GB = 1.6
"""Tamanho aproximado de download do shard `ViT-G/14` (`1.309` tensores visuais, `~1,54 GiB`) do Muse Glimmer 1.5 INT4."""

DISCO_DFLASH2_PADRAO_GB = 2
"""Espaço livre mínimo (em GB) para baixar o proponente `DFlash2` padrão (`~1,4 GB`)."""

TAMANHO_DFLASH2_PADRAO_GB = 1.4
"""Tamanho aproximado de download do proponente `DFlash2` padrão (`~1,4 GB`)."""

DISCO_DFLASH2_GLIMMER15_GB = 3
"""Espaço livre mínimo (em GB) para baixar o proponente oficial `DFlash2` INT4 (`~1,63 GiB`) do Muse Glimmer 1.5."""

TAMANHO_DFLASH2_GLIMMER15_GB = 1.7
"""Tamanho aproximado de download do proponente oficial `Muse-Glimmer-1.5-30B-INT4-assistant` (`~1,63 GiB`)."""


def _disco_visao_modelo_gb(modelo: dict) -> int:
    """Espaço livre mínimo (em GB) exigido para extrair apenas a torre de visão de `modelo`."""
    return DISCO_VISAO_GLIMMER15_GB if modelo.get("model_type") == "muse_glimmer" else DISCO_VISAO_GB


def _tamanho_visao_modelo_gb(modelo: dict) -> float:
    """Tamanho aproximado de download (em GB) da torre de visão de `modelo`."""
    return TAMANHO_VISAO_GLIMMER15_GB if modelo.get("model_type") == "muse_glimmer" else float(TAMANHO_VISAO_GB)


def _disco_dflash2_modelo_gb(modelo: dict) -> int:
    """Espaço livre mínimo (em GB) exigido para extrair apenas o proponente `DFlash2` de `modelo`."""
    return DISCO_DFLASH2_GLIMMER15_GB if modelo.get("model_type") == "muse_glimmer" else DISCO_DFLASH2_PADRAO_GB


def _tamanho_dflash2_modelo_gb(modelo: dict) -> float:
    """Tamanho aproximado de download (em GB) do proponente `DFlash2` de `modelo`."""
    return TAMANHO_DFLASH2_GLIMMER15_GB if modelo.get("model_type") == "muse_glimmer" else TAMANHO_DFLASH2_PADRAO_GB


def _bytes_ja_gravados_pasta_gb(pasta: Path) -> float:
    """Soma em GiB (`bytes / 2**30`) os arquivos regulares já presentes em `pasta` (e `vision/` + `dflash2/`) para retomada."""
    if not pasta.is_dir():
        return 0.0
    total = 0
    for sub in (pasta, pasta / "vision", pasta / "dflash2"):
        if not sub.is_dir():
            continue
        try:
            for item in sub.iterdir():
                if item.is_file():
                    try:
                        total += item.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total / (2**30)

DISCO_SHARED_BF16_GB = 4
"""Espaço livre mínimo (em GB) verificado no `pull` para reescrever um shard por vez na migração `shared_expert` `v1 -> v2`
(maior shard do tronco ~3,4 GiB + margem de segurança + +176,25 MiB líquidos do BF16)."""

TAMANHO_SHARED_BF16_GB = 0.25
"""Tamanho real de download dos 120 tensores BF16 do `shared_expert` (`40 * 3 * 512 * 2048 * 2 B = 240 MiB = ~0,25 GB`)."""

MAXIMO_UINT32 = 2**32 - 1
"""Maior valor das opções numéricas do residente (lidas como uint32_t pelo motor)."""


def texto_nao_vazio(valor: str) -> str:
    """Tipo do argparse para caminhos e nomes passados ao motor.

    @param valor Texto da linha de comando.
    @return str O próprio texto, sem normalizar: o motor compara caminhos pelo texto exato.
    @throws argparse.ArgumentTypeError Se o texto for vazio.
    @llmdoc O residente grava `pesos=` na assinatura da carga como escrito, e o servidor usa o mesmo texto no argv
            do motor; por isso nada aqui resolve nem normaliza o caminho.
    """
    if not valor:
        raise argparse.ArgumentTypeError("must not be empty")
    return valor


def caminho_absoluto(valor: str) -> str:
    """Tipo do argparse para os caminhos do `serve`, que roda com outro diretório de trabalho.

    @param valor Texto da linha de comando.
    @return str Caminho absoluto, resolvido a partir do diretório de quem chamou o `napkin`.
    @throws argparse.ArgumentTypeError Se o texto for vazio.
    @llmdoc O servidor roda em `PASTA_SERVIDOR`; sem isto, um caminho relativo mudaria de base. Vale só para
            caminhos que o motor não compara pelo texto (os do residente seguem em `texto_nao_vazio`).
    """
    return os.path.abspath(texto_nao_vazio(valor))


def inteiro_positivo(valor: str) -> int:
    """Tipo do argparse para as opções numéricas do residente.

    @param valor Texto da linha de comando.
    @return int Inteiro entre 1 e `MAXIMO_UINT32`.
    @throws argparse.ArgumentTypeError Se não for inteiro decimal nesse intervalo.
    @llmdoc O residente lê esses valores com `std::stoul` para `uint32_t`; a faixa é conferida antes.
    """
    if not valor.isdecimal() or not 1 <= int(valor) <= MAXIMO_UINT32:
        raise argparse.ArgumentTypeError(f"expected an integer from 1 to {MAXIMO_UINT32}, got {valor!r}")
    return int(valor)


def porta_tcp(valor: str) -> int:
    """Tipo do argparse para a porta do servidor.

    @param valor Texto da linha de comando.
    @return int Porta entre 1 e 65535.
    @throws argparse.ArgumentTypeError Se não for inteiro decimal nesse intervalo.
    @llmdoc A porta 0 (efêmera) do servidor interno fica fora da CLI pública.
    """
    if not valor.isdecimal() or not 1 <= int(valor) <= 65535:
        raise argparse.ArgumentTypeError(f"expected a TCP port from 1 to 65535, got {valor!r}")
    return int(valor)


@dataclass(frozen=True)
class Traducao:
    """Tradução de uma opção pública da CLI para o argv interno do motor.

    @llmdoc `interna` é o modelo das partes do argv interno; `{}` recebe o valor. `tipo` None indica opção sem
            valor (presente → `interna` inteira; ausente → nada). Opção com valor e sem `padrao` só entra no argv
            interno quando dada, e o padrão do próprio motor vale. `grupo` reúne opções exclusivas entre si.
    """

    publica: str
    destino: str
    interna: tuple[str, ...]
    ajuda: str
    tipo: Callable[[str], object] | None = None
    padrao: object = None
    escolhas: tuple | None = None
    metavar: str | None = None
    grupo: str | None = None


TRADUCOES_SERVIDOR = (
    Traducao("--host", "endereco", ("--host", "{}"), "listen address (default: 127.0.0.1)",
             texto_nao_vazio, padrao="127.0.0.1", metavar="ADDRESS"),
    Traducao("--port", "porta", ("--port", "{}"), "TCP port (default: 8080)", porta_tcp, padrao=8080, metavar="PORT"),
    Traducao("--model", "modelo_servido", (), "model id: serve the real engine on the running resident (napkin "
             "resident), with the engine package in kernels\\<model id>; the mode (normal or fast) comes from the "
             "resident, and a model that is not in memory is loaded in fast mode. Default: the models already in memory; "
             "with none, a menu of the downloaded models and the mode, which then loads the chosen one; the menu also "
             "asks the slots (only those that fit) and the KV cache unless --slots, --context or --kv-cache is given. The "
             "dashboard and the web chat load, replace and unload models while the server runs", texto_nao_vazio,
             metavar="ID", grupo="motor"),
    Traducao("--engine-config", "motor_configuracao", ("--engine-config", "{}"),
             "engine config JSON (resident registry, engine DLL, slot profiles): serve the real engine; a relative "
             "path is resolved from the current folder", caminho_absoluto, metavar="FILE", grupo="motor"),
    Traducao("--simulated", "motor_simulado", ("--simulated",), "serve the simulated engine (no GPU), for "
             "client tests", grupo="motor"),
    Traducao("--slots", "vagas", ("--slots", "{}"), "concurrent request slots: 1, 2 or 4 (default: from the engine "
             "config; with --model, the model's default; with no --model, the menu asks)", int, escolhas=(1, 2, 4), metavar="{1,2,4}"),
    Traducao("--metrics-db", "banco", ("--metrics-db", "{}"), "SQLite file for the metrics; a relative path is resolved "
             "from the current folder (default: inside the server folder of the package)", caminho_absoluto,
             metavar="FILE"),
    Traducao("--allow-external", "permitir_externo", ("--allow-external",), "allow a listen address outside loopback; "
             "also needs --allowed-hosts and a token"),
    Traducao("--allowed-hosts", "hosts_permitidos", ("--allowed-hosts", "{}"), "comma separated names or addresses "
             "accepted in the Host header", texto_nao_vazio, metavar="LIST"),
    Traducao("--allowed-origins", "origens_permitidas", ("--allowed-origins", "{}"), "comma separated origins accepted "
             "from browsers, for example https://chat.example.com", texto_nao_vazio, metavar="LIST"),
    Traducao("--token-file", "arquivo_token", ("--token-file", "{}"), "file with the API token (or set NAPKIN_API_TOKEN); "
             "a relative path is resolved from the current folder", caminho_absoluto, metavar="FILE"),
    Traducao("--allow-no-token", "permitir_sem_token", ("--allow-no-token",), "allow external access without a token, on "
             "a machine isolated by a firewall"),
    Traducao("--quiet", "silencioso", ("--quiet",), "turn the access log off"),
)
"""Opções públicas de `napkin serve` → opções do `python -m napkin.server` (`principal` do `__main__`)."""


class OpcaoUnica(argparse.Action):
    """Ação do argparse que recusa a mesma opção dada duas vezes.

    @llmdoc O argparse padrão fica com o último valor; o residente recusa chave repetida, e a CLI pública falha antes.
            Com `nargs=0`, grava `const` (opção sem valor).
    """

    def __call__(self, parser, namespace, values, option_string=None):
        """Grava o valor, ou falha se a opção já apareceu.

        @param parser Parser em uso.
        @param namespace Namespace em construção.
        @param values Valor convertido (lista vazia em opção sem valor).
        @param option_string Grafia usada na linha de comando.
        @return None.
        @throws SystemExit Pelo `parser.error`, com a opção repetida.
        @llmdoc As opções vistas ficam em `namespace._opcoes_vistas`.
        """
        vistas = getattr(namespace, "_opcoes_vistas", set())
        if self.dest in vistas:
            parser.error(f"{option_string} given more than once")
        vistas.add(self.dest)
        namespace._opcoes_vistas = vistas
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)


def registrar_traducoes(parser: argparse.ArgumentParser, traducoes: tuple[Traducao, ...]) -> None:
    """Registra no parser as opções públicas de uma tabela de tradução.

    @param parser Parser do subcomando.
    @param traducoes Tabela de tradução (`TRADUCOES_SERVIDOR`).
    @return None.
    @llmdoc Opções do mesmo `grupo` vão para um grupo mutuamente exclusivo, opcional: quem usa a tabela decide o que
            fazer sem nenhuma delas (o `serve` escolhe o modelo, `escolher_modelo_servido`).
    """
    grupos: dict[str, argparse._MutuallyExclusiveGroup] = {}
    for t in traducoes:
        alvo = parser
        if t.grupo is not None:
            if t.grupo not in grupos:
                grupos[t.grupo] = parser.add_mutually_exclusive_group()
            alvo = grupos[t.grupo]
        if t.tipo is None:
            alvo.add_argument(t.publica, dest=t.destino, action=OpcaoUnica, nargs=0, const=True, default=False,
                              help=t.ajuda)
        else:
            alvo.add_argument(t.publica, dest=t.destino, action=OpcaoUnica, type=t.tipo, default=t.padrao,
                              choices=t.escolhas, metavar=t.metavar, help=t.ajuda)


def traduzir_opcoes(traducoes: tuple[Traducao, ...], argumentos: argparse.Namespace) -> list[str]:
    """Traduz as opções públicas lidas para as partes do argv interno.

    @param traducoes Tabela de tradução.
    @param argumentos Namespace do argparse.
    @return list[str] Partes do argv interno, na ordem da tabela.
    @llmdoc Opção sem valor entra quando presente; opção com valor entra quando tem valor (dado ou `padrao`).
    """
    internos: list[str] = []
    for t in traducoes:
        valor = getattr(argumentos, t.destino)
        if t.tipo is None:
            if valor:
                internos.extend(t.interna)
        elif valor is not None:
            internos.extend(parte.replace("{}", str(valor)) for parte in t.interna)
    return internos


def modelo_por_id(identificador: str) -> dict:
    """Entrada de um id de modelo, do catálogo ou importado.

    @param identificador Id do modelo (`models/catalog.json` ou variante de `napkin import`).
    @return dict Entrada do modelo.
    @throws SystemExit Se o id não existir, com a lista dos ids aceitos.
    @llmdoc Único ponto que traduz `--model` em entrada do catálogo.
    """
    modelos = todos_modelos()
    modelo = next((m for m in modelos if m["id"] == identificador), None)
    if modelo is None:
        raise SystemExit(f"unknown model: {identificador} (known: {', '.join(m['id'] for m in modelos)})")
    return modelo


def modelo_do_catalogo(identificador: str) -> dict:
    """Entrada de um modelo do catálogo, para os comandos que baixam ou constroem o motor.

    @param identificador Id do modelo (`models/catalog.json`).
    @return dict Entrada do catálogo.
    @throws SystemExit Id desconhecido, ou de uma variante importada, que usa o motor do modelo base.
    """
    modelo = modelo_por_id(identificador)
    if modelo.get("base"):
        raise SystemExit(f"{identificador} was added with 'napkin import' and runs on the engine of {modelo['base']}: "
                         f"use {modelo['base']} here")
    return modelo


def todos_modelos() -> list[dict]:
    """Modelos do catálogo seguidos das variantes importadas para a raiz dos pesos.

    @return list[dict] Entradas de `carregar_catalogo` e de `variantes.listar_variantes`.
    """
    catalogo = carregar_catalogo()
    return catalogo + variantes.listar_variantes(pasta_pesos_raiz(), catalogo)


def _entrada_dos_pesos(pasta: Path, modelo: dict) -> dict:
    """Entrada dos pesos de uma pasta já conferida: a da variante, quando ela tem o manifesto, ou a do catálogo.

    @param pasta Pasta de pesos.
    @param modelo Entrada do catálogo reconhecida pelo formato.
    @return dict Entrada da variante ou `modelo`.
    @throws SystemExit Manifesto inválido ou de outro modelo base.
    """
    try:
        manifesto = variantes.ler_manifesto(pasta)
        return modelo if manifesto is None else variantes.entrada_da_variante(manifesto, modelo)
    except ValueError as erro:
        raise SystemExit(str(erro)) from None


def ler_json_pesos(caminho: Path, como_corrigir: str) -> dict:
    """Lê um JSON da pasta de pesos.

    @param caminho Arquivo (`config.json` ou `model.safetensors.index.json`).
    @param como_corrigir Frase com a correção, anexada à mensagem de erro.
    @return dict Conteúdo decodificado.
    @throws SystemExit Se o arquivo faltar, não for JSON ou não for um objeto.
    @llmdoc Arquivo ausente na pasta de pesos quase sempre é download interrompido ou pasta errada.
    """
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"{caminho} not found: {como_corrigir}") from None
    except (OSError, json.JSONDecodeError) as erro:
        raise SystemExit(f"{caminho} could not be read ({erro}): {como_corrigir}") from None
    if not isinstance(dados, dict):
        raise SystemExit(f"{caminho} is not a JSON object: {como_corrigir}")
    return dados


def _shard_safetensors_completo(caminho: Path) -> bool:
    """Confere se um arquivo `.safetensors` contém todos os bytes declarados no seu cabeçalho.

    @param caminho Caminho do arquivo `.safetensors`.
    @return bool True se o cabeçalho for legível e o tamanho do arquivo corresponder exatamente ao fim dos dados.
    @llmdoc Lê apenas os 8 bytes de tamanho + JSON do cabeçalho (milissegundos mesmo em 123 GB) para recusar
            shards truncados.
    """
    try:
        tamanho_arquivo = caminho.stat().st_size
        if tamanho_arquivo < 8:
            return False
        with open(caminho, "rb") as arquivo:
            tam_cab = struct.unpack("<Q", arquivo.read(8))[0]
            if tam_cab == 0 or tam_cab > 64 * 1024 * 1024 or 8 + tam_cab > tamanho_arquivo:
                return False
            cabecalho = json.loads(arquivo.read(tam_cab))
        if not isinstance(cabecalho, dict):
            return False
        fim_dados = 0
        for chave, valor in cabecalho.items():
            if chave == "__metadata__":
                continue
            if not isinstance(valor, dict) or not isinstance(valor.get("data_offsets"), list) or len(valor["data_offsets"]) != 2:
                return False
            fim_dados = max(fim_dados, int(valor["data_offsets"][1]))
        return tamanho_arquivo == 8 + tam_cab + fim_dados
    except (OSError, ValueError, TypeError, struct.error):
        return False


def ler_config_local() -> dict:
    """Lê `dados/config.json` (configuração local não versionada), devolvendo `{}` quando ausente.

    @return dict Objeto JSON de configuração local.
    @throws SystemExit Se `dados/config.json` existir e estiver corrompido ou não for um objeto JSON.
    @llmdoc `/dados/` está no `.gitignore`, portanto `dados/config.json` sobrevive intacto a qualquer `git pull`.
    """
    if not CAMINHO_CONFIG_LOCAL.is_file():
        return {}
    try:
        dados = json.loads(CAMINHO_CONFIG_LOCAL.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as erro:
        raise SystemExit(f"could not read {CAMINHO_CONFIG_LOCAL}: {erro}") from None
    if not isinstance(dados, dict):
        raise SystemExit(f"{CAMINHO_CONFIG_LOCAL} must contain a JSON object")
    return dados


def salvar_config_local(dados: dict) -> None:
    """Grava `dados/config.json` de forma atômica (ou remove o arquivo quando `dados` fica vazio).

    @param dados Mapeamento a gravar em `dados/config.json`.
    @return None
    @llmdoc Usa escrita em `.tmp` + `os.replace` para evitar corrupção por queda de energia ou interrupção.
    """
    if not dados:
        CAMINHO_CONFIG_LOCAL.unlink(missing_ok=True)
        return
    CAMINHO_CONFIG_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    temporario = CAMINHO_CONFIG_LOCAL.with_name(CAMINHO_CONFIG_LOCAL.name + ".tmp")
    temporario.write_text(json.dumps(dados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, CAMINHO_CONFIG_LOCAL)


def _eh_wsl() -> bool:
    """Indica se o processo roda sob WSL2 no Linux.

    @return bool Verdadeiro em kernel Linux sob WSL2 (`/dev/dxg` presente ou `"microsoft"` em `uname().release`).
    @llmdoc Usado por `resolver_pasta_pesos_raiz` (tradução de `G:\\...` compartilhado em `dados/config.json` para
            `/mnt/g/...`) e por `conferir_memoria` (orientação de `.wslconfig` em vez de falso erro de RAM física).
    """
    if eh_windows():
        return False
    if Path("/dev/dxg").exists():
        return True
    try:
        return "microsoft" in os.uname().release.lower()
    except AttributeError:
        return False


def _normalizar_caminho_pesos(valor: str, origem: str) -> Path:
    """Valida e normaliza um caminho absoluto de `weights_dir` (com tradução Windows → `/mnt/<letra>` no WSL2).

    @param valor Valor cru vindo de `NAPKIN_WEIGHTS_DIR` ou `dados/config.json`.
    @param origem Rótulo da fonte para mensagens de erro.
    @return Path Caminho absoluto válido no SO corrente.
    @throws SystemExit Se o caminho não for absoluto (ou for caminho Windows fora do Windows/WSL2).
    @llmdoc Permite compartilhar o mesmo `dados/config.json` (`G:\\NAPKIN\\weights`) entre Windows 11 e WSL2 sem
            editar o arquivo a cada troca de ambiente; no Linux bare-metal exige caminho POSIX absoluto.
    """
    texto = valor.strip()
    if not eh_windows() and len(texto) >= 3 and texto[0].isalpha() and texto[1] == ":" and texto[2] in ("\\", "/"):
        if _eh_wsl():
            letra = texto[0].lower()
            resto = texto[3:].replace("\\", "/").lstrip("/")
            return Path(f"/mnt/{letra}") / resto if resto else Path(f"/mnt/{letra}")
        raise SystemExit(f"{origem}: Windows drive path {valor!r} is not valid on native Linux; "
                         "set a POSIX path with 'napkin config --weights-dir /path/to/weights' or NAPKIN_WEIGHTS_DIR")
    caminho = Path(texto).expanduser()
    if not caminho.is_absolute():
        raise SystemExit(f"{origem}: must be an absolute path (got {valor!r})")
    return caminho


def resolver_pasta_pesos_raiz() -> tuple[Path, str]:
    """Resolve a pasta raiz efetiva dos pesos e a fonte que a definiu.

    @return tuple[Path, str] `(caminho, origem)` onde `origem` é `NAPKIN_WEIGHTS_DIR`, o caminho de `dados/config.json`
            ou `"default"`.
    @throws SystemExit Se `weights_dir` em `dados/config.json` não for string não vazia ou não for caminho absoluto.
    @llmdoc Precedência: `NAPKIN_WEIGHTS_DIR` > `dados/config.json["weights_dir"]` > `PASTA_PESOS_PADRAO`. Flags
            explícitas na CLI (`--weights` / `--weights-root`) sempre têm prioridade acima desta função. Em WSL2,
            caminhos Windows `X:\\...` de `dados/config.json` são traduzidos automaticamente para `/mnt/x/...`.
    """
    env_dir = os.environ.get(VARIAVEL_PESOS_DIR, "").strip()
    if env_dir:
        return _normalizar_caminho_pesos(env_dir, VARIAVEL_PESOS_DIR), VARIAVEL_PESOS_DIR
    cfg = ler_config_local()
    if "weights_dir" in cfg:
        valor = cfg["weights_dir"]
        if not isinstance(valor, str) or not valor.strip():
            raise SystemExit(f"{CAMINHO_CONFIG_LOCAL}: 'weights_dir' must be a non-empty string")
        return _normalizar_caminho_pesos(valor, str(CAMINHO_CONFIG_LOCAL)), str(CAMINHO_CONFIG_LOCAL)
    return PASTA_PESOS_PADRAO, "default"


def pasta_pesos_raiz() -> Path:
    """Pasta raiz efetiva dos pesos (`NAPKIN_WEIGHTS_DIR` > `dados/config.json` > `PASTA_PESOS_PADRAO`).

    @return Path Diretório raiz onde ficam as subpastas `<id>` de cada modelo.
    @llmdoc Fonte única consultada por `doctor`, `pull`, `resident`, `package`, `serve` e `variantes.escrever_variantes`.
    """
    return resolver_pasta_pesos_raiz()[0]


def conferir_pesos(pasta: Path, como_corrigir: str) -> dict:
    """Confere uma pasta de pesos e diz de que modelo ela é.

    @param pasta Pasta do checkpoint que o motor carrega.
    @param como_corrigir Frase com a correção para pasta ou manifesto ausente.
    @return dict Entrada do catálogo do modelo dos pesos.
    @throws SystemExit Pasta ausente; manifesto/índice ausente ou ilegível; modelo fora do catálogo; checkpoint fora
            do formato do motor; arquivo de peso ausente ou truncado.
    @llmdoc Suporta dois formatos oficiais:
            1. Qwen/Quark (`config.json` com `quant_method == "quark"` + `model.safetensors.index.json` +
               `TENSORES_FORMATO_MOTOR`);
            2. Mistral 5 Nano (`params.json` + `tekken.json` + `consolidated.safetensors.index.json` +
               `TENSORES_MISTRAL5_OBRIGATORIOS`).
            Não lê os pesos: só JSONs e conferência estrutural dos cabeçalhos safetensors.
    """
    if not pasta.is_dir():
        raise SystemExit(f"weights folder {pasta} not found: {como_corrigir}")
    modelos = carregar_catalogo()
    if not (pasta / "config.json").is_file() and (pasta / "params.json").is_file():
        params = ler_json_pesos(pasta / "params.json", como_corrigir)
        modelo = next((m for m in modelos if m["model_type"] == "nemochonk"), None)
        if modelo is None:
            raise SystemExit(f"{pasta / 'params.json'} looks like Mistral 5 Nano, which is not listed in {CATALOGO}")
        if params.get("dim") != 3072 or params.get("vocab_size") != 262144 or params.get("n_layers") != 72:
            raise SystemExit(f"{pasta / 'params.json'} dimensions do not match {modelo['id']} (expected dim=3072, "
                             "vocab_size=262144, n_layers=72)")
        if not (pasta / "tekken.json").is_file():
            raise SystemExit(f"{pasta} is missing tekken.json for {modelo['id']}")
        indice = ler_json_pesos(pasta / "consolidated.safetensors.index.json",
                                f"the download is incomplete; check the {modelo['id']} shards in {pasta}")
        mapa = indice.get("weight_map")
        if not isinstance(mapa, dict):
            raise SystemExit(f"{pasta / 'consolidated.safetensors.index.json'} has no weight_map")
        faltam_tensores = [t for t in TENSORES_MISTRAL5_OBRIGATORIOS if t not in mapa]
        if faltam_tensores:
            raise SystemExit(f"{pasta} is not a complete {modelo['id']} checkpoint "
                             f"(missing {', '.join(faltam_tensores)})")
        arquivos = sorted(set(mapa.values()))
        faltam = [a for a in arquivos if not (pasta / a).is_file()]
        if faltam:
            raise SystemExit(f"{pasta} is incomplete: {len(faltam)} of {len(arquivos)} weight files are missing "
                             f"(first: {faltam[0]})")
        incompletos = [a for a in arquivos if a.endswith(".safetensors") and not _shard_safetensors_completo(pasta / a)]
        if incompletos:
            raise SystemExit(f"{pasta} is incomplete: {len(incompletos)} of {len(arquivos)} weight files are truncated "
                             f"or headers-only (first: {incompletos[0]})")
        return _entrada_dos_pesos(pasta, modelo)

    config = ler_json_pesos(pasta / "config.json", como_corrigir)
    tipo = config.get("model_type")
    if tipo is None and isinstance(config.get("text_config"), dict):
        tipo = config["text_config"].get("model_type")
    modelo = next((m for m in modelos if m["model_type"] == tipo), None)
    if modelo is None:
        raise SystemExit(f"{pasta / 'config.json'} has model_type {tipo!r}, which NAPKIN does not serve (supported: "
                         f"{', '.join(m['id'] for m in modelos)})")
    baixar = f"download {modelo['huggingface']} with 'napkin pull {modelo['id']}'"
    if tipo == "muse_glimmer":
        txt_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        dims_mod = modelo.get("dimensions") or {}
        if (
            txt_cfg.get("num_hidden_layers") != dims_mod.get("layers", 52)
            or txt_cfg.get("hidden_size") != dims_mod.get("hidden", 6656)
            or txt_cfg.get("intermediate_size") != dims_mod.get("intermediate", 19968)
            or txt_cfg.get("vocab_size") != dims_mod.get("vocab", 202048)
        ):
            raise SystemExit(
                f"{pasta / 'config.json'} dimensions do not match {modelo['id']} "
                f"(expected 52 layers, hidden=6656, intermediate=19968, vocab=202048): {baixar}"
            )
        if not (pasta / "tokenizer.json").is_file():
            raise SystemExit(f"{pasta} is missing tokenizer.json for {modelo['id']}: {baixar}")
        arq_indice_g15 = pasta / "model.safetensors.index.json"
        arq_unico_g15 = pasta / "model.safetensors"
        if arq_indice_g15.is_file():
            ind_g15 = ler_json_pesos(
                arq_indice_g15,
                f"the download is incomplete; run 'napkin pull {modelo['id']}' again to resume it",
            )
            mapa_g15 = ind_g15.get("weight_map")
            if not isinstance(mapa_g15, dict) or not mapa_g15:
                raise SystemExit(f"{arq_indice_g15} has no weight_map: {baixar}")
            arquivos_g15 = sorted(set(mapa_g15.values()))
        elif arq_unico_g15.is_file():
            if not _shard_safetensors_completo(arq_unico_g15):
                raise SystemExit(f"{arq_unico_g15} is truncated or corrupt: {baixar}")
            with open(arq_unico_g15, "rb") as f_st:
                tam_cab_st = struct.unpack("<Q", f_st.read(8))[0]
                cab_st = json.loads(f_st.read(tam_cab_st))
            mapa_g15 = {k: "model.safetensors" for k in cab_st if k != "__metadata__"}
            arquivos_g15 = ["model.safetensors"]
        else:
            raise SystemExit(
                f"{pasta} is missing model.safetensors.index.json; run 'napkin pull {modelo['id']}' to finish downloading"
            )
        if (
            "model.language_model.layers.0.self_attn.qkv_gate_proj.weight" in mapa_g15
            or any(isinstance(k, str) and k.endswith(".weight_scale_2") for k in mapa_g15)
            or ("lm_head.weight" in mapa_g15 and "lm_head.weight_packed" not in mapa_g15)
        ):
            raise SystemExit(
                f"{pasta} holds a non-INT4 {modelo['id']} checkpoint; NAPKIN loads Meta's official QAT INT4 weights "
                f"({modelo['huggingface']}): remove {pasta} and {baixar}"
            )
        obrigatorios_g15 = ["model.language_model.norm.weight"]
        for mod_q4 in ("model.language_model.embed_tokens", "lm_head"):
            for sufixo_q4 in ("weight_packed", "weight_scale", "weight_offset"):
                obrigatorios_g15.append(f"{mod_q4}.{sufixo_q4}")
        for c_idx in range(int(dims_mod.get("layers", 52))):
            pfx_c = f"model.language_model.layers.{c_idx}."
            for nm_norm in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ):
                obrigatorios_g15.append(pfx_c + nm_norm)
            for prj_cru in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ):
                for sufixo_q4 in ("weight_packed", "weight_scale", "weight_offset"):
                    obrigatorios_g15.append(f"{pfx_c}{prj_cru}.{sufixo_q4}")
        faltam_t_g15 = [t for t in obrigatorios_g15 if t not in mapa_g15]
        if faltam_t_g15:
            raise SystemExit(
                f"{pasta} is not a complete {modelo['id']} QAT INT4 checkpoint "
                f"({len(faltam_t_g15)} tensors missing, first: {faltam_t_g15[0]}): {baixar}"
            )
        faltam_arq_g15 = [a for a in arquivos_g15 if not (pasta / a).is_file()]
        if faltam_arq_g15:
            raise SystemExit(
                f"{pasta} is incomplete: {len(faltam_arq_g15)} of {len(arquivos_g15)} weight files are missing "
                f"(first: {faltam_arq_g15[0]}); run 'napkin pull {modelo['id']}' again to resume"
            )
        incompletos_g15 = [
            a for a in arquivos_g15 if a.endswith(".safetensors") and not _shard_safetensors_completo(pasta / a)
        ]
        if incompletos_g15:
            raise SystemExit(
                f"{pasta} is incomplete: {len(incompletos_g15)} of {len(arquivos_g15)} weight files are truncated "
                f"(first: {incompletos_g15[0]}); run 'napkin pull {modelo['id']}' again"
            )
        return _entrada_dos_pesos(pasta, modelo)

    quantizacao = config.get("quantization_config")
    if not isinstance(quantizacao, dict) or quantizacao.get("quant_method") != "quark":
        raise SystemExit(f"{pasta} holds {modelo['id']}, but not AMD's Quark MXFP4 checkpoint that NAPKIN loads: "
                         f"{baixar}")
    indice = ler_json_pesos(pasta / "model.safetensors.index.json",
                            f"the download is incomplete; run 'napkin pull {modelo['id']}' again to resume it")
    mapa = indice.get("weight_map")
    if not isinstance(mapa, dict):
        raise SystemExit(f"{pasta / 'model.safetensors.index.json'} has no weight_map: {baixar}")
    faltam_tensores = [t for t in TENSORES_FORMATO_MOTOR if t not in mapa]
    if faltam_tensores:
        raise SystemExit(f"{pasta} is not in the engine format (the index lacks {', '.join(faltam_tensores)}): "
                         f"{baixar}")
    arquivos = sorted(set(mapa.values()))
    faltam = [a for a in arquivos if not (pasta / a).is_file()]
    if faltam:
        raise SystemExit(f"{pasta} is incomplete: {len(faltam)} of {len(arquivos)} weight files are missing (first: "
                         f"{faltam[0]}); run 'napkin pull {modelo['id']}' again to resume the download")
    incompletos = [a for a in arquivos if a.endswith(".safetensors") and not _shard_safetensors_completo(pasta / a)]
    if incompletos:
        raise SystemExit(f"{pasta} is incomplete: {len(incompletos)} of {len(arquivos)} weight files are truncated "
                         f"or headers-only (first: {incompletos[0]}); run 'napkin pull {modelo['id']}' again")
    if tipo == "qwen4_moe":
        from .converters.recibo_qwen4 import conversao_v2_incompleta
        if conversao_v2_incompleta(pasta):
            raise SystemExit(
                f"{pasta} has an incomplete v2 conversion in progress; run 'napkin pull {modelo['id']}' again to finish it"
            )
    return _entrada_dos_pesos(pasta, modelo)


def pesos_prontos(pasta: Path, modelo: dict) -> bool:
    """Diz se a pasta já tem os pesos completos de um modelo.

    @param pasta Pasta `<raiz dos pesos>/<id>`.
    @param modelo Entrada do catálogo esperada.
    @return bool Verdadeiro quando `conferir_pesos` aceita a pasta e ela é desse modelo.
    @llmdoc Reaproveita `conferir_pesos` (só JSON e existência dos shards, segundos): qualquer motivo de recusa dele
            (pasta ausente, download incompleto, formato errado) vira falso, e o `pull` baixa ou retoma.
    """
    try:
        return conferir_pesos(pasta, "")["id"] == modelo["id"]
    except SystemExit:
        return False


def escolher_modelo_baixado() -> dict:
    """Escolhe um dos modelos baixados na pasta raiz de pesos (`pasta_pesos_raiz()`) quando o comando veio sem `--model`.

    @return dict Entrada do catálogo do modelo escolhido.
    @throws SystemExit Nenhum modelo baixado; vários modelos sem terminal interativo para perguntar; resposta que não
            é um número da lista.
    @llmdoc Com um modelo só, ele é o escolhido, sem pergunta. Com vários, mostra a lista numerada na ordem do
            catálogo e pergunta, com Enter escolhendo o primeiro. Sem terminal interativo (entrada redirecionada),
            não adivinha: falha listando os ids para o `--model`.
    """
    raiz_pesos = pasta_pesos_raiz()
    baixados = [m for m in todos_modelos() if (raiz_pesos / m["id"]).is_dir()]
    if not baixados:
        raise SystemExit(f"no downloaded model found in {raiz_pesos}: download one with 'napkin pull', "
                         "or pass the weights folder with --weights <folder>")
    if len(baixados) == 1:
        return baixados[0]
    if not sys.stdin.isatty():
        raise SystemExit(f"several models found in {raiz_pesos} "
                         f"({', '.join(m['id'] for m in baixados)}): choose one with --model <id>")
    print("Models downloaded in this folder:")
    for numero, m in enumerate(baixados, start=1):
        print(f"  {numero}. {m['id']:<22} {m['name']}")
    resposta = input("Model to run [1]: ").strip() or "1"
    if not resposta.isdigit() or not 1 <= int(resposta) <= len(baixados):
        raise SystemExit(f"'{resposta}' is not in the list: run again and type a number from 1 to {len(baixados)}")
    return baixados[int(resposta) - 1]


def resolver_pesos(modelo_pedido: str | None, pesos_dados: str | None) -> tuple[dict, str]:
    """Escolhe o modelo e a pasta de pesos do `resident`.

    @param modelo_pedido Id de `--model`, ou None.
    @param pesos_dados Texto de `--weights`, ou None.
    @return tuple[dict, str] Entrada do catálogo e o texto da pasta de pesos passado ao residente.
    @throws SystemExit Modelo desconhecido; nenhum modelo em `PASTA_PESOS_PADRAO` sem `--model` ou escolha recusada
            por `escolher_modelo_baixado`; `--model` diferente do modelo dos pesos; pasta incompleta ou fora do
            formato (`conferir_pesos`).
    @llmdoc Sem `--weights`, procura em `weights/<id>`: o de `--model` ou, sem ele, o escolhido por
            `escolher_modelo_baixado` (o único baixado, ou o do menu). Com `--weights`, o modelo sai do `config.json`
            da pasta e o texto vai ao residente como escrito (o motor compara o caminho pelo texto). Nunca escolhe
            um modelo por padrão quando há dúvida.
    """
    pedido = modelo_por_id(modelo_pedido) if modelo_pedido is not None else None
    if pesos_dados is not None:
        modelo = conferir_pesos(Path(pesos_dados), "check the folder given in --weights")
        pasta_texto = pesos_dados
    else:
        if pedido is None:
            pedido = escolher_modelo_baixado()
        pasta = pasta_pesos_raiz() / pedido["id"]
        modelo = conferir_pesos(pasta, f"download the model with 'napkin pull {pedido['id']}', or pass the weights "
                                       "folder with --weights <folder>")
        pasta_texto = str(pasta)
    if pedido is not None and modelo["id"] != pedido["id"]:
        raise SystemExit(f"--model {pedido['id']} does not match the weights in {pasta_texto}, which are "
                         f"{modelo['id']}")
    return modelo, pasta_texto


def resolver_kernels(modelo: dict, kernels_dados: str | None) -> str:
    """Acha o executável do residente no build de um modelo (100% sem HSACO externo).

    @param modelo Entrada do catálogo.
    @param kernels_dados Texto de `--kernels`, ou None para `kernels/<id>`.
    @return str Caminho do executável residente (`napkin-resident.exe` / `napkin-resident`).
    @throws SystemExit Se o executável residente faltar, com a pasta procurada e as duas formas de corrigir.
    @llmdoc Todos os kernels gfx1151 residem diretamente na biblioteca compartilhada do motor e no residente;
            nenhum arquivo `.hsaco` é exigido no NAPKIN.
    """
    motor_id = variantes.id_motor(modelo)
    pasta = kernels_dados if kernels_dados is not None else str(PASTA_KERNELS_PADRAO / motor_id)
    executavel = os.path.join(pasta, NOME_EXECUTAVEL_RESIDENTE)
    if not os.path.isfile(executavel):
        raise SystemExit(f"engine build for {modelo['id']} not found in {pasta} (missing {NOME_EXECUTAVEL_RESIDENTE}): "
                         f"install it with 'napkin pull {modelo['id']}', or pass the folder with --kernels <folder>")
    return executavel


def argv_residente(argumentos: argparse.Namespace) -> tuple[list[str], dict, int]:
    """Monta o argv interno do residente dos pesos.

    @param argumentos Opções de `napkin resident`.
    @return tuple[list[str], dict, int] Argv (`napkin-resident` do build do modelo seguido das chaves
            `chave=valor`), a entrada do catálogo do modelo e o modo `gdn_mxfp4` pedido (0 sem `--fast`).
    @throws SystemExit Pelas resoluções de pesos e de build, quando algo falta ou `--fast` não tem `fast_mode` no catálogo.
    @llmdoc O contexto declarado é o `context_max` do modelo no catálogo, e o canal de controle recebe um nome
            `napkin-<hex>` aleatório, que o registro da carga guarda. Com `--fast`, adiciona `gdn_mxfp4=<fast_mode>`
            conforme o modo validado em `models/catalog.json`.
    """
    modelo, pesos = resolver_pesos(argumentos.model, argumentos.weights)
    usa_eco = bool(getattr(argumentos, "eco_mode", False))
    pediu_no_npu = bool(getattr(argumentos, "no_npu", False))
    pediu_force_npu = bool(getattr(argumentos, "force_npu", False))
    if usa_eco:
        validar_modo_eco_modelo(modelo)
    from . import seguranca_npu
    sem_npu_efetivo, aviso_sem_npu = seguranca_npu.resolver_modo_sem_npu_subida(
        no_npu=pediu_no_npu,
        force_npu=pediu_force_npu,
        modo_eco=usa_eco,
        emitir_aviso=not getattr(argumentos, "dry_run", False),
    )
    setattr(argumentos, "_aviso_sem_npu", aviso_sem_npu)
    executavel = resolver_kernels(modelo, argumentos.kernels)
    opcoes = [f"controle=napkin-{secrets.token_hex(16)}", f"contexto={modelo['context_max']}", "manter_vivo=1",
              "mxfp4_delta_e8m0=1"]
    if sem_npu_efetivo:
        opcoes.append("sem_npu=1")
    modo_gdn = 0
    exige_fast_no_eco = usa_eco and not eco_aceita_modo_normal(modelo)
    if argumentos.fast or exige_fast_no_eco:
        if exige_fast_no_eco and not argumentos.fast and not getattr(argumentos, "dry_run", False):
            print("Eco mode implies --fast (selective MXFP4) on this model to enable full-layer NPU prefill offload.",
                  file=sys.stderr, flush=True)
        modo_fast = modelo.get("fast_mode")
        if not isinstance(modo_fast, int) or isinstance(modo_fast, bool) or modo_fast not in (1, 2, 3, 4, 5, 6):
            raise SystemExit(f"--fast is not configured for {modelo['id']} in {CATALOGO}")
        opcoes.append(f"gdn_mxfp4={modo_fast}")
        modo_gdn = modo_fast
    return [executavel, f"pesos={pesos}", *opcoes], modelo, modo_gdn


def argv_servidor(argumentos: argparse.Namespace) -> list[str]:
    """Monta o argv interno do servidor HTTP.

    @param argumentos Opções de `napkin serve`.
    @return list[str] Este Python com `-m napkin.server` e as opções internas.
    @llmdoc Roda com o diretório de trabalho em `PASTA_SERVIDOR`, onde o pacote público põe o módulo.
    """
    return [sys.executable, "-m", MODULO_SERVIDOR, *traduzir_opcoes(TRADUCOES_SERVIDOR, argumentos)]


def _formatar_comando(argv: list[str]) -> str:
    """Formata um argv como linha de comando nativa do sistema operacional atual.

    @param argv Lista de argumentos.
    @return str Linha formatada (`subprocess.list2cmdline` no Windows, `shlex.join` no Linux/POSIX).
    """
    return subprocess.list2cmdline(argv) if eh_windows() else shlex.join(argv)


def executar_ou_mostrar(argv: list[str], exigido: Path, ausente: str, diretorio: Path | None,
                        mostrar: bool, ambiente: dict[str, str] | None = None) -> int:
    """Mostra o argv interno ou executa o processo.

    @param argv argv interno.
    @param exigido Arquivo que precisa existir para executar.
    @param ausente Mensagem quando `exigido` falta.
    @param diretorio Diretório de trabalho do processo, ou None para o atual.
    @param mostrar Verdadeiro com `--dry-run`: imprime a linha de comando nativa e não executa nada.
    @param ambiente Ambiente do processo, ou None para herdar o desta CLI.
    @return int 0 no `--dry-run`; senão o código de saída do processo.
    @throws SystemExit Se `exigido` não existir (só fora do `--dry-run`).
    @llmdoc A linha impressa usa as regras de aspas do SO atual (`_formatar_comando`). A espera é a de
            `esperar_processo`, que não mata o filho no primeiro Ctrl+C.
    """
    if mostrar:
        print(_formatar_comando(argv))
        return 0
    if not exigido.is_file():
        raise SystemExit(f"{exigido} not found: {ausente}")
    return esperar_processo(subprocess.Popen(argv, cwd=diretorio, env=ambiente))


def esperar_processo(processo: subprocess.Popen) -> int:
    """Espera o processo filho sair, deixando-o encerrar sozinho no Ctrl+C ou SIGTERM.

    @param processo Processo já iniciado.
    @return int Código de saída do processo.
    @throws OSError Se o `kill` do segundo Ctrl+C ou SIGTERM tardio falhar. O primeiro sinal só encaminha/avisa e
            continua esperando; o segundo encerra o filho à força e espera a saída dele; nenhum KeyboardInterrupt sai
            daqui.
    @llmdoc O Ctrl+C do console chega também ao filho (mesmo grupo de console), que roda o próprio encerramento
            (o `finally` do servidor fecha a troca com o residente e grava as métricas). No POSIX, quando `SIGINT` ou
            `SIGTERM` chega só a esta CLI (ex.: `kill` ou automação), o primeiro encaminha `SIGTERM` ao filho uma única
            vez para disparar o desligamento gracioso idempotente sem interromper o `finally`; um `SIGTERM` posterior só
            força `kill` após carência de 2,0 s (evitando `SIGKILL` prematuro quando `timeout`/pgid entrega dois
            `SIGTERM` seguidos). Os tratadores anteriores de `SIGTERM` e `SIGBREAK` são restaurados em `finally` ao
            sair.
    """
    sigbreak_anterior = None
    if hasattr(signal, "SIGBREAK"):
        sigbreak_anterior = signal.signal(signal.SIGBREAK, signal.default_int_handler)
    encaminhado = False
    primeiro_sigterm = 0.0
    carencia_sigterm_s = 2.0

    def encaminhar_termino_posix() -> None:
        nonlocal encaminhado, primeiro_sigterm
        if os.name != "nt" and not encaminhado and processo.poll() is None:
            encaminhado = True
            primeiro_sigterm = time.monotonic()
            try:
                processo.send_signal(signal.SIGTERM)
            except OSError:
                pass

    def tratar_sigterm_cli(_sinal, _quadro) -> None:
        if not encaminhado:
            encaminhar_termino_posix()
        elif processo.poll() is None and (time.monotonic() - primeiro_sigterm) >= carencia_sigterm_s:
            try:
                processo.kill()
            except OSError:
                pass

    sigterm_anterior = None
    instala_sigterm = os.name != "nt" and hasattr(signal, "SIGTERM")
    if instala_sigterm:
        sigterm_anterior = signal.signal(signal.SIGTERM, tratar_sigterm_cli)
    interrupcoes = 0
    try:
        while True:
            try:
                return processo.wait()
            except KeyboardInterrupt:
                interrupcoes += 1
                if interrupcoes == 1:
                    encaminhar_termino_posix()
                    print("napkin: waiting for the process to shut down (press Ctrl+C again to force it)",
                          file=sys.stderr, flush=True)
                else:
                    processo.kill()
    finally:
        if instala_sigterm:
            signal.signal(signal.SIGTERM, sigterm_anterior)
        if sigbreak_anterior is not None and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, sigbreak_anterior)


def resident(argumentos: argparse.Namespace) -> int:
    """Sobe o residente dos pesos e grava o registro da carga, ou descarrega o residente com `--stop`.

    @param argumentos Opções de `napkin resident`.
    @return int 0 com o residente pronto em segundo plano, encerrado (Ctrl+C em `--foreground` ou `--stop`) ou no
            `--dry-run`; o código do residente se ele sair sozinho em `--foreground`.
    @throws SystemExit Sem os pesos ou sem o build do modelo (conferidos também no `--dry-run`), com outro residente
            vivo ou com falha na subida.
    @llmdoc `--stop` ignora as demais opções. O `--dry-run` faz todas as conferências e só imprime a linha de comando.
            Sem ele, o módulo `residente` sobe o processo, confere o estado e grava
            `dados/residente/compartilhado.json` (`PASTA_DADOS_RESIDENTE`) com a DLL do mesmo build
            (`kernels/<id>/napkin-engine.dll`), que o `serve` lê.
    """
    from . import residente as modulo_residente
    if argumentos.stop:
        return modulo_residente.parar_residente(
            PASTA_DADOS_RESIDENTE,
            modelo_id=argumentos.model,
            permitir_sudo_interativo=True,
        )
    usa_eco = bool(getattr(argumentos, "eco_mode", False))
    aplicar_potencia_sistema = bool(getattr(argumentos, "apply_system_power", False))
    if aplicar_potencia_sistema and not usa_eco:
        raise SystemExit("--apply-system-power requires --eco-mode (for example: napkin resident --eco-mode --apply-system-power)")
    if not argumentos.dry_run:
        from . import memoria_unificada
        memoria_unificada.exigir_modo_memoria_unificada(comando="napkin resident")
    argv, modelo, modo_gdn = argv_residente(argumentos)
    if argumentos.dry_run:
        print(_formatar_comando(argv))
        return 0
    sem_npu_efetivo = "sem_npu=1" in argv
    from . import pacote
    if not sem_npu_efetivo:
        validar_politica_npu_modelo(modelo, pacote.molde_do_modelo(modelo))
    from .estado_atualizacao import registrar_residente
    registrar_residente(RAIZ, argv, modelo, argumentos)
    watts_eco: int | None = None
    motor_dll = os.path.join(os.path.dirname(argv[0]), NOME_DLL_MOTOR)
    aplicou_eco_nesta_subida = False
    id_carga_eco: str | None = None
    tentou_fclk_nesta_subida = False
    id_carga_fclk: str | None = None
    try:
        if usa_eco:
            registro_vivo = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
            vivo_ant = modulo_residente.residente_registrado_vivo(registro_vivo)
            if vivo_ant is not None:
                modelo_ant = "?"
                try:
                    modelo_ant = json.loads(registro_vivo.read_text(encoding="utf-8")).get("modelo", "?")
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    modelo_ant = "?"
                raise SystemExit(
                    f"a resident is already running (PID {vivo_ant['PID']}, model {modelo_ant}); "
                    "stop it first with 'napkin resident --stop'"
                )
            from . import energia as modulo_energia
            if aplicar_potencia_sistema:
                id_carga_eco = modulo_energia.gerar_id_instancia_lease_eco()
                modulo_energia.registrar_detentor_lease_eco(PASTA_DADOS_RESIDENTE, id_carga_eco)
            watts_eco = modulo_energia.aplicar_limite_potencia_eco(
                PASTA_DADOS_RESIDENTE, aplicar_no_host=aplicar_potencia_sistema
            )
            aplicou_eco_nesta_subida = bool(aplicar_potencia_sistema)
        if not sem_npu_efetivo and not eh_windows():
            from . import seguranca_npu as modulo_seguranca_npu
            id_carga_fclk = modulo_seguranca_npu.gerar_id_instancia_lease_fclk()
            modulo_seguranca_npu.registrar_detentor_lease_fclk_linux(PASTA_DADOS_RESIDENTE, id_carga_fclk)
            tentou_fclk_nesta_subida = True
            modulo_seguranca_npu.garantir_fclk_npu_subida_linux(
                PASTA_DADOS_RESIDENTE,
                no_npu=False,
                force_npu=bool(getattr(argumentos, "force_npu", False)),
                instancia_id=id_carga_fclk,
                pasta_residente=PASTA_DADOS_RESIDENTE,
            )
        return modulo_residente.rodar_residente(
            argv,
            modelo=modelo,
            pasta_dados=PASTA_DADOS_RESIDENTE,
            motor_dll=motor_dll,
            gdn_mxfp4=modo_gdn,
            primeiro_plano=argumentos.foreground,
            modo_eco=usa_eco,
            aplicar_potencia_sistema=aplicar_potencia_sistema,
            limite_potencia_eco_w=watts_eco,
            instancia_lease_carga_eco=id_carga_eco,
            instancia_lease_carga_fclk=id_carga_fclk,
            sem_npu=sem_npu_efetivo,
            aviso_sem_npu=getattr(argumentos, "_aviso_sem_npu", None),
        )
    except BaseException:
        if id_carga_fclk is not None:
            from . import seguranca_npu as modulo_seguranca_npu
            modulo_seguranca_npu.remover_detentor_lease_fclk_linux(PASTA_DADOS_RESIDENTE, id_carga_fclk)
            id_carga_fclk = None
        if tentou_fclk_nesta_subida:
            modulo_residente._restaurar_fclk_npu_se_nenhum_vivo(PASTA_DADOS_RESIDENTE)
        if id_carga_eco is not None:
            from . import energia as modulo_energia
            modulo_energia.remover_detentor_lease_eco(PASTA_DADOS_RESIDENTE, id_carga_eco)
            id_carga_eco = None
        if usa_eco and aplicou_eco_nesta_subida:
            modulo_residente._restaurar_eco_se_nenhum_vivo(PASTA_DADOS_RESIDENTE, restaurar_energia_eco=True)
        raise
    finally:
        if id_carga_fclk is not None:
            from . import seguranca_npu as modulo_seguranca_npu
            modulo_seguranca_npu.remover_detentor_lease_fclk_linux(PASTA_DADOS_RESIDENTE, id_carga_fclk)
        if id_carga_eco is not None:
            from . import energia as modulo_energia
            modulo_energia.remover_detentor_lease_eco(PASTA_DADOS_RESIDENTE, id_carga_eco)


DISPOSITIVO_NPU_LINUX = Path("/dev/accel/accel0")
"""Dispositivo padrão que o driver `amdxdna` do kernel cria para a NPU quando há apenas um acelerador."""


def _localizar_npu_amdxdna_linux(
    raiz_sys_accel: Path = Path("/sys/class/accel"),
    raiz_dev_accel: Path = Path("/dev/accel"),
) -> tuple[Path, Path] | None:
    """Varre `/sys/class/accel/accel*` procurando o acelerador gerenciado pelo driver `amdxdna`.

    @param raiz_sys_accel Diretório `/sys/class/accel`.
    @param raiz_dev_accel Diretório `/dev/accel`.
    @return tuple[Path, Path] | None `(caminho_dev, caminho_fw_version)` do dispositivo `amdxdna`, ou `None`.
    @llmdoc Em máquinas Linux com múltiplos aceleradores em `/sys/class/accel/accel*`, identifica a NPU XDNA 2 pelo
            symlink `device/driver` apontando para `amdxdna`. Mantém fallback para `DISPOSITIVO_NPU_LINUX` quando
            `/sys/class/accel` não está povoado (ex.: mocks de testes unitários).
    """
    candidatos_amdxdna: list[tuple[Path, Path]] = []
    if raiz_sys_accel.is_dir():
        for ent in sorted(raiz_sys_accel.glob("accel*")):
            nome = ent.name
            if not (nome.startswith("accel") and nome[5:].isdigit()):
                continue
            link_drv = ent / "device" / "driver"
            nome_drv = ""
            try:
                nome_drv = Path(os.readlink(link_drv)).name
            except OSError:
                try:
                    if link_drv.exists():
                        nome_drv = link_drv.resolve().name
                except OSError:
                    nome_drv = ""
            if nome_drv == "amdxdna":
                candidatos_amdxdna.append((raiz_dev_accel / nome, ent / "device" / "fw_version"))
    if candidatos_amdxdna:
        for dev_cand, fw_cand in candidatos_amdxdna:
            if dev_cand.exists():
                return dev_cand, fw_cand
        return candidatos_amdxdna[0]
    if DISPOSITIVO_NPU_LINUX.exists():
        return DISPOSITIVO_NPU_LINUX, Path("/sys/class/accel/accel0/device/fw_version")
    return None


def npu_disponivel(estado_residente: dict | None = None) -> tuple[bool, str]:
    """Verifica se a NPU está disponível para a rota `NPU_entrada`.

    @param estado_residente Bloco `estado` do registro do residente vivo, ou None.
    @return tuple[bool, str] `(True, "")` quando a NPU pode ser usada; `(False, motivo)` quando comprovadamente não: no
            Windows, sem driver/dispositivo NPU, sem `xrt-smi.exe` ou sem `xrt_coreutil.dll`; no Linux, sem dispositivo
            `amdxdna` em `/sys/class/accel/accel*` (`/dev/accel/accel*`) ou sem permissão de leitura e escrita nele.
    @throws SystemExit Se `xrt-smi.exe` e `xrt_coreutil.dll` estiverem presentes mas a consulta WMI/PowerShell falhar
            (erro transitório), pois a NPU é obrigatória.
    @llmdoc No Linux varre `/sys/class/accel/accel*` pelo driver `amdxdna` e confere `R_OK | W_OK` no nó `/dev/accel/*`
            correspondente. No Windows checa `npu_xrt_disponivel`, `System32\\AMD\\xrt-smi.exe`, `xrt_coreutil.dll` e
            `conferir_npu()` via WMI.
    """
    if os.name != "nt":
        achado = _localizar_npu_amdxdna_linux()
        if achado is None:
            return False, f"no amdxdna NPU device ({DISPOSITIVO_NPU_LINUX})"
        dev_npu, _ = achado
        if not dev_npu.exists():
            return False, f"no {dev_npu}"
        if not os.access(dev_npu, os.R_OK | os.W_OK):
            return False, f"no permission to use {dev_npu}"
        if isinstance(estado_residente, dict) and estado_residente.get("npu_xrt_disponivel") is False:
            return False, "the resident was loaded without the NPU; load the weights again"
        return True, ""
    if isinstance(estado_residente, dict) and estado_residente.get("npu_xrt_disponivel") is False:
        return False, "xrt_coreutil.dll was not loaded by the resident"
    xrt = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "AMD" / "xrt-smi.exe"
    if not xrt.exists():
        return False, f"{xrt} is missing"
    if not isinstance(estado_residente, dict) or estado_residente.get("npu_xrt_disponivel") is not True:
        try:
            ctypes.WinDLL("xrt_coreutil.dll")
        except OSError as erro:
            return False, f"xrt_coreutil.dll could not be loaded ({erro})"
    try:
        resultado = conferir_npu()
    except (RuntimeError, OSError, json.JSONDecodeError, KeyError, ValueError, AttributeError, TypeError) as erro:
        raise SystemExit(
            f"could not verify NPU availability via Windows WMI ({erro}); NPU is mandatory on Windows"
        )
    if resultado.estado == "fail":
        return False, resultado.mensagem
    return True, ""


def validar_politica_npu_modelo(modelo: dict, molde: dict, *, estado_residente: dict | None = None) -> None:
    """Exige a NPU antes da carga, da troca de modelo e da geração de um perfil.

    @param modelo Entrada do catálogo ou variante importada.
    @param molde Molde do motor base.
    @param estado_residente Estado da carga viva, se houver.
    @throws SystemExit Se o molde não usa a NPU ou o dispositivo não está disponível.
    """
    if (molde.get("lote") or {}).get("lote_rota") != "NPU_entrada":
        raise SystemExit(f"{modelo['id']}: the engine template must use NPU_entrada")
    disponivel, motivo = npu_disponivel(estado_residente)
    if not disponivel:
        raise SystemExit(f"{modelo['id']}: NPU required but unavailable ({motivo})")


MODELOS_MODO_ECO = ("qwen4-35b-a3b", "qwen3.8-flash-next", "mistral-5-nano", "muse-glimmer-1.5")
"""Motores base que suportam `--eco-mode` (`< 40 W`, `36 W` SPL/sPPT/fPPT + descarregamento estendido na NPU de `~1 W`)."""

MODELOS_MODO_ECO_NORMAL = ("qwen4-35b-a3b", "muse-glimmer-1.5")
"""Motores base que suportam `--eco-mode` também no modo Normal (`gdn_mxfp4=0`), sem exigir `--fast`."""


def eco_aceita_modo_normal(modelo: dict) -> bool:
    """Indica se o motor base de `modelo` suporta `--eco-mode` também no modo Normal (`gdn_mxfp4=0`).

    @param modelo Entrada do catálogo ou variante importada.
    @return bool Verdadeiro para `qwen4-35b-a3b` e `muse-glimmer-1.5` (e variantes); falso para `qwen3.8-flash-next` e `mistral-5-nano`.
    """
    return variantes.id_motor(modelo) in MODELOS_MODO_ECO_NORMAL


def validar_modo_eco_modelo(modelo: dict) -> None:
    """Valida que `--eco-mode` (`< 40 W`) foi pedido para um motor suportado (`MODELOS_MODO_ECO`).

    @param modelo Entrada do catálogo ou variante importada.
    @return None
    @throws SystemExit Se o motor base do modelo não estiver em `MODELOS_MODO_ECO`.
    """
    if variantes.id_motor(modelo) not in MODELOS_MODO_ECO:
        aceitos = ", ".join(MODELOS_MODO_ECO)
        raise SystemExit(f"{modelo['id']}: --eco-mode is only supported on {aceitos} (< 40 W APU profile)")


def _resolver_registro_residente_modelo(modelo_id: str | None = None) -> tuple[Path, dict | None]:
    """Localiza o arquivo de registro vivo de `modelo_id` (`dados/residente/<modelo_id>.json` primeiro, depois `compartilhado.json`).

    @param modelo_id Identificador opcional do modelo procurado; `None` consulta `compartilhado.json` ou o primeiro residente vivo.
    @return tuple[Path, dict | None] `(caminho_registro, dados_do_registro_vivo_ou_None)`.
    @throws SystemExit Se um arquivo de registro candidato existir e estiver ilegível/corrompido.
    @llmdoc Permite `napkin serve --model A` e seus auxiliares consultarem `dados/residente/A.json` mesmo quando um
            segundo residente co-residente `B` foi subido depois e sobrescreveu o espelho legado `compartilhado.json`.
    """
    from . import residente as modulo_residente

    legado = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modelo_id is not None:
        try:
            reg_modelo = modulo_residente.caminho_registro_modelo(PASTA_DADOS_RESIDENTE, modelo_id)
        except ValueError:
            reg_modelo = legado
        if reg_modelo != legado and modulo_residente.residente_registrado_vivo(reg_modelo) is not None:
            dados_mod = json.loads(reg_modelo.read_text(encoding="utf-8"))
            if dados_mod.get("modelo") == modelo_id:
                return reg_modelo, dados_mod
        if modulo_residente.residente_registrado_vivo(legado) is not None:
            dados_leg = json.loads(legado.read_text(encoding="utf-8"))
            if dados_leg.get("modelo") == modelo_id:
                return legado, dados_leg
            vivos = modulo_residente.consultar_residentes_vivos(PASTA_DADOS_RESIDENTE)
            if modelo_id in vivos:
                info = vivos[modelo_id]
                return Path(info["caminho_registro"]), {k: v for k, v in info.items() if k != "caminho_registro"}
            return legado, dados_leg
        vivos = modulo_residente.consultar_residentes_vivos(PASTA_DADOS_RESIDENTE)
        if modelo_id in vivos:
            info = vivos[modelo_id]
            return Path(info["caminho_registro"]), {k: v for k, v in info.items() if k != "caminho_registro"}
        if vivos:
            outro = next(iter(vivos.values()))
            return Path(outro["caminho_registro"]), {k: v for k, v in outro.items() if k != "caminho_registro"}
        return reg_modelo, None

    if modulo_residente.residente_registrado_vivo(legado) is not None:
        return legado, json.loads(legado.read_text(encoding="utf-8"))
    vivos = modulo_residente.consultar_residentes_vivos(PASTA_DADOS_RESIDENTE)
    if vivos:
        primeiro = next(iter(vivos.values()))
        return Path(primeiro["caminho_registro"]), {k: v for k, v in primeiro.items() if k != "caminho_registro"}
    return legado, None


def configuracao_do_modelo(modelo_id: str, vagas_pedidas: int | None, contexto_pedido: int | None,
                           conferir_memoria: bool, kv_cache: str | None = None,
                           no_npu: bool = False, kv_pool: int | None = None,
                           usar_yarn: bool = False, modo_eco: bool = False,
                           force_npu: bool = False, *, garantir_fclk_linux: bool = False, kv_preguicoso: bool = False) -> tuple[Path, int]:
    """Monta a configuração do motor real de `serve --model` para o residente vivo.

    @param modelo_id Id do catálogo.
    @param vagas_pedidas `--slots`, ou None para as vagas padrão do molde.
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe com essas vagas.
    @param conferir_memoria Falso com `--no-memory-check` (quem mede uma combinação nova).
    @param kv_cache Formato do KV cache QSA (`"bf16"` padrão δ=0 ou `"fp8"` opt-in OCP FP8 E4M3FN).
    @param no_npu Verdadeiro com `--no-npu`: o residente vivo tem de ter subido sem NPU.
    @param kv_pool Capacidade total do pool KV compartilhado em tokens (`--kv-pool`, múltiplo de 16), ou None.
    @param usar_yarn Verdadeiro com `--yarn` para habilitar contextos com `yarn_fator > 1`.
    @param modo_eco Verdadeiro com `--eco-mode` (`< 40 W`, ativa offload estendido na NPU nos 3 motores).
    @return tuple[Path, int] A configuração gerada em `dados/motor` e as vagas.
    @throws SystemExit Modelo sem molde ou com o pacote incompleto, sem residente vivo, residente de outro modelo ou
            que não aceita mais sessões (`residente.motivo_inutilizado`), sem `manter_vivo` ou Delta-E8M0, com um modo `gdn_mxfp4` que não é o normal nem o `fast_mode` do catálogo,
            NPU desativada ou ausente, ou combinação (vagas, contexto) fora do
            molde ou que não cabe na memória (`pacote.escolher_combinacao`).
    @llmdoc Consulta primeiro `dados/residente/<modelo_id>.json` quando vivo e só depois o espelho legado
            `compartilhado.json`, permitindo servir `A` mesmo quando `B` foi carregado depois. O modo sai de
            `estado.gdn_mxfp4_modo` (0 = normal, `fast_mode` do catálogo = fast). O uso da NPU é o do residente.
    """
    from . import pacote
    modelo = modelo_por_id(modelo_id)
    molde = pacote.molde_do_modelo(modelo)
    motor_id = variantes.id_motor(modelo)
    pasta_pacote = PASTA_KERNELS_PADRAO / motor_id
    registro, dados = _resolver_registro_residente_modelo(modelo["id"])
    pasta_pesos_reg = None
    if dados is not None and dados.get("modelo") == modelo["id"]:
        pesos_str = (dados.get("contrato_carga") or {}).get("pesos")
        if pesos_str:
            pasta_pesos_reg = Path(pesos_str)
    faltas = pacote.conferir_pacote(molde, pasta_pacote, pasta_pesos=pasta_pesos_reg)
    if faltas:
        raise SystemExit(f"the engine of {modelo['id']} is incomplete in {pasta_pacote} ({len(faltas)} missing, e.g. "
                         f"{faltas[0]}): install it with 'napkin pull {modelo['id']}'")
    if no_npu and force_npu:
        raise SystemExit("use only one of --no-npu and --force-npu at a time")
    if dados is None:
        dica_nonpu = " --no-npu" if no_npu else ""
        raise SystemExit(f"no resident is running: load the weights first with 'napkin resident --model "
                         f"{modelo['id']}{dica_nonpu}' (add --fast for the fast mode)")
    if dados.get("modelo") != modelo["id"]:
        raise SystemExit(f"the running resident holds {dados.get('modelo')}, not {modelo['id']}: unload it with "
                         f"'napkin resident --stop' and load {modelo['id']}")
    from .residente import motivo_inutilizado
    inutilizado = motivo_inutilizado(PASTA_DADOS_RESIDENTE, dados)
    if inutilizado is not None:
        raise SystemExit(f"the running resident of {modelo['id']} accepts no new session after an engine error "
                         f"({inutilizado}): unload it with 'napkin resident --stop' and load {modelo['id']} again")
    estado = dados.get("estado") or {}
    if not estado.get("manter_vivo") or not estado.get("mxfp4_delta_e8m0"):
        raise SystemExit("the running resident has no keep-alive or no Delta-E8M0, and the server needs both: restart it "
                         "with 'napkin resident --stop' and 'napkin resident'")
    if "gdn_mxfp4_modo" not in estado:
        raise SystemExit(f"the registry {registro} has no gdn_mxfp4_modo: restart the resident with this version")
    gdn = estado["gdn_mxfp4_modo"]
    if gdn == 0:
        modo = "normal"
    elif gdn == modelo.get("fast_mode"):
        modo = "fast"
    else:
        raise SystemExit(f"the running resident uses gdn_mxfp4={gdn}, which is neither the normal mode (0) nor the "
                         f"fast mode of {modelo['id']} ({modelo.get('fast_mode')})")
    livre_gpu = (estado.get("pronto") or {}).get("livre_GPU")
    if conferir_memoria and not isinstance(livre_gpu, int):
        raise SystemExit(f"the registry {registro} has no free GPU memory (estado.pronto.livre_GPU): restart the "
                         "resident with this version")
    vagas, contexto, kv_efetivo = pacote.escolher_perfil(
        molde, vagas_pedidas, contexto_pedido, livre_gpu, memoria_host_livre(), kv_cache=kv_cache, kv_pool_tokens=kv_pool,
        incluir_yarn=usar_yarn, conferir_memoria=conferir_memoria)
    from . import seguranca_npu
    residente_sem_npu = bool(
        dados.get("sem_npu")
        or estado.get("sem_npu")
        or (estado.get("npu_xrt_disponivel") is False)
    )
    if no_npu and not residente_sem_npu:
        raise SystemExit(
            f"the running resident of {modelo['id']} was loaded with NPU active; stop it first with "
            f"'napkin resident --stop' and reload with 'napkin resident --model {modelo['id']} --no-npu'"
        )
    if force_npu and residente_sem_npu:
        raise SystemExit(
            f"the running resident of {modelo['id']} was loaded without NPU (--no-npu); stop it first with "
            f"'napkin resident --stop' and reload with 'napkin resident --model {modelo['id']} --force-npu'"
        )
    modo_eco_efetivo = bool(modo_eco or dados.get("modo_eco"))
    if residente_sem_npu:
        if modo_eco_efetivo:
            raise SystemExit("--eco-mode cannot be combined with --no-npu (the running resident was loaded without NPU)")
        aviso_salvo = dados.get("aviso_sem_npu")
        if isinstance(aviso_salvo, str) and aviso_salvo.strip():
            print(aviso_salvo, file=sys.stderr, flush=True)
    else:
        diag_srv = seguranca_npu.avaliar_seguranca_npu_plataforma()
        if diag_srv.desativar_npu_automatico:
            if force_npu:
                seguranca_npu.resolver_modo_sem_npu_subida(
                    no_npu=False, force_npu=True, modo_eco=modo_eco_efetivo, emitir_aviso=True, diagnostico=diag_srv
                )
            else:
                if diag_srv.banner_aviso:
                    print(diag_srv.banner_aviso, file=sys.stderr, flush=True)
                raise SystemExit(
                    f"Strix Halo NPU safety check triggered ({diag_srv.motivo_curto}), while the running resident of "
                    f"{modelo['id']} was loaded with NPU enabled. Stop it with 'napkin resident --stop' and restart "
                    f"(or fix FCLK / pass --force-npu)."
                )
        elif (
            (diag_srv.precisa_fixar_fclk_linux or diag_srv.firmware_indeterminado_linux)
            and garantir_fclk_linux
            and not eh_windows()
        ):
            seguranca_npu.garantir_fclk_npu_subida_linux(
                PASTA_DADOS_RESIDENTE, no_npu=False, force_npu=force_npu
            )
        elif diag_srv.banner_aviso:
            print(diag_srv.banner_aviso, file=sys.stderr, flush=True)
        validar_politica_npu_modelo(modelo, molde, estado_residente=estado)
    if modo_eco_efetivo:
        validar_modo_eco_modelo(modelo)
        if gdn == 0 and not eco_aceita_modo_normal(modelo):
            raise SystemExit(
                f"the running resident loaded {modelo['id']} in normal mode (gdn_mxfp4=0), which disables full-layer "
                f"NPU offload; --eco-mode requires --fast on {modelo['id']}. Run: napkin resident --stop && napkin "
                f"serve --model {modelo['id']} --eco-mode"
            )
    configuracao = pacote.montar_configuracao(molde, registro, dados, vagas, contexto, pasta_pacote,
                                              PASTA_DADOS_MOTOR, gdn, modo, kv_cache=kv_efetivo,
                                              kv_pool_tokens=kv_pool, usar_yarn=usar_yarn,
                                              modo_eco=modo_eco_efetivo, sem_npu=residente_sem_npu, kv_preguicoso=kv_preguicoso)
    watts_efetivo = dados.get("limite_potencia_eco_w")
    if modo_eco_efetivo:
        if isinstance(watts_efetivo, int) and not isinstance(watts_efetivo, bool):
            etiqueta_eco = f", eco {watts_efetivo}W (<=40W verified)"
        else:
            etiqueta_eco = ", eco (power-saving plan verified)"
    else:
        etiqueta_eco = ""
    etiqueta_kv = ", FP8 KV cache" if kv_efetivo == "fp8" else ""
    etiqueta_pool = f", KV pool {kv_pool:,}" if kv_pool is not None else ""
    etiqueta_yarn = ", YaRN" if usar_yarn else ""
    etiqueta_acel = "GPU-only (--no-npu)" if residente_sem_npu else "NPU"
    print(f"Serving {modelo['name']} ({modo} mode{etiqueta_eco}{etiqueta_kv}{etiqueta_pool}{etiqueta_yarn}, {etiqueta_acel}, "
          f"{vagas} slot{'s' if vagas > 1 else ''} of {contexto:,} tokens) with {configuracao}", flush=True)
    return configuracao, vagas


def _modelo_exige_visao_no_pull(modelo: dict) -> bool:
    """Diz se um modelo com conversor streaming também precisa extrair a torre de visão no `pull`.

    @param modelo Entrada do catálogo (`models/catalog.json`).
    @return bool Verdadeiro quando o modelo tem `converter` e o molde `models/engines/<id>.json` declara `visao`.
    @llmdoc Mantém `models/engines/<id>.json` como fonte única de verdade para quais modelos habilitam visão.
            Leitura tolerante a molde ausente ou malformado para não derrubar `pull --recommend-only` nem o download
            de outro modelo do catálogo (a validação estrita do molde ocorre em `package` e `serve`).
    """
    if modelo.get("converter") is None:
        return False
    from . import pacote
    caminho = pacote.caminho_molde(modelo["id"])
    if not caminho.is_file():
        return False
    try:
        molde = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(molde, dict)
        and molde.get("versao") == 1
        and molde.get("modelo") == modelo["id"]
        and bool(molde.get("visao"))
    )


def _visao_pendente_no_pull(pasta: Path, modelo: dict) -> bool:
    """Diz se falta baixar/validar a torre de visão em `<pasta>/vision/torre_visao.safetensors`.

    @param pasta Pasta `<raiz dos pesos>/<id>`.
    @param modelo Entrada do catálogo.
    @return bool Verdadeiro quando o modelo exige visão no `pull` e o shard local ainda não está íntegro.
    @llmdoc Não impede `conferir_pesos` nem `napkin resident` (que carregam apenas os pesos de texto); serve para o
            `pull` completar a torre visual sem rebaixar os pesos de texto.
    """
    if not _modelo_exige_visao_no_pull(modelo):
        return False
    from . import pacote
    fmt_vis = "vit_g14" if modelo.get("model_type") == "muse_glimmer" else (
        "pixtral" if modelo.get("model_type") == "nemochonk" else "qwen"
    )
    ok, _ = pacote.validar_shard_visao(
        pasta / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO,
        formato=fmt_vis,
    )
    return not ok


def _dflash2_pendente_no_pull(pasta: Path, modelo: dict) -> bool:
    """Diz se falta baixar/validar o proponente `DFlash2` em `<pasta>/dflash2` nos modelos cujo `pull` o instala na pasta de pesos."""
    drafter_cfg = (modelo.get("converter") or {}).get("drafter") or (
        modelo.get("drafter") if modelo.get("model_type") == "muse_glimmer" else None
    )
    if not isinstance(drafter_cfg, dict) or not drafter_cfg.get("huggingface"):
        return False
    from . import pacote
    caminho_molde = pacote.caminho_molde(modelo["id"])
    if not caminho_molde.is_file():
        return False
    molde = pacote.carregar_molde(modelo["id"])
    if not molde.get("dflash2"):
        return False
    _, ok_df2, _ = pacote.resolver_pasta_dflash2(molde, PASTA_KERNELS_PADRAO / modelo["id"], pasta_pesos=pasta)
    return not ok_df2


def _mtp_pendente_no_pull(pasta: Path, modelo: dict) -> bool:
    """Diz se a pasta tem um MTP diferente do que o catálogo pede.

    @param pasta Pasta `<raiz dos pesos>/<id>`, com os pesos completos.
    @param modelo Entrada do catálogo.
    @return bool Verdadeiro quando `converter.mtp` existe e o recibo da pasta não registra essa revisão.
    @llmdoc Não impede `napkin resident`: o motor aceita os dois, e o MTP só muda quantos rascunhos são aceitos.
    """
    mtp = (modelo.get("converter") or {}).get("mtp")
    if mtp is None:
        return False
    from .converters.recibo_qwen4 import mtp_atualizado
    return not mtp_atualizado(pasta, repositorio=mtp["huggingface"], revisao=mtp["revision"])


def _shared_expert_pendente_no_pull(pasta: Path, modelo: dict) -> bool:
    """Diz se a pasta ainda tem `shared_expert` em MXFP4 (`v1`) e precisa da migração BF16 (`v2`).

    @param pasta Pasta `<raiz dos pesos>/<id>`, com os pesos de texto completos.
    @param modelo Entrada do catálogo.
    @return bool Verdadeiro quando `converter.type == 'qwen4_mxfp4_plefp8'` e a pasta ainda não está em `v2`.
    @llmdoc Não impede `napkin resident` (que carrega tanto `v1` quanto `v2`); permite que `napkin pull` atualize
            apenas os 120 tensores `shared_expert` em BF16 (~240 MiB baixados, +176,25 MiB líquidos no disco) no lugar.
    """
    conversor = modelo.get("converter")
    if not isinstance(conversor, dict) or conversor.get("type") != "qwen4_mxfp4_plefp8":
        return False
    from .converters.recibo_qwen4 import shared_expert_bf16_atualizado
    return not shared_expert_bf16_atualizado(pasta)


def _disco_shared_pendente_gb(pasta: Path, modelo: dict) -> int:
    """Retorna os GB livres exigidos para concluir a atualização `shared_expert` (`0` quando falta só o recibo JSON)."""
    conversor = modelo.get("converter")
    if not isinstance(conversor, dict) or conversor.get("type") != "qwen4_mxfp4_plefp8":
        return 0
    from .converters.recibo_qwen4 import apenas_recibo_v2_pendente
    return 0 if apenas_recibo_v2_pendente(pasta) else DISCO_SHARED_BF16_GB


def package(argumentos: argparse.Namespace) -> int:
    """Instala o pacote do motor de um modelo em `kernels/<id>`, ou regrava a lista de artefatos do molde.

    @param argumentos Opções (`model`, `--source`, `--weights`, `--record`, `--release`, `--tag`).
    @return int 0.
    @throws SystemExit Modelo desconhecido, combinação de opções inválida ou falha da instalação (módulo `pacote`) ou
            da montagem do release (módulo `release`).
    @llmdoc `--record` e `--release` são para quem gera o pacote: o primeiro lista a origem no molde versionado; o
            segundo monta as partes do GitHub Releases (com os binários de `kernels/<id>`) e grava a seção `release`
            no molde (tag padrão `engine-<id>-v1`). `--weights` sobrescreve
            `weights/<id>` para reaproveitar pesos/visão baixados com `pull --weights-root`. Passa `modelo` do
            catálogo para `instalar_pacote` decidir entre extração local (`conversor_torre_visao`) ou streaming
            (`conversor_qwen4`).
    """
    from . import pacote
    modelo = modelo_do_catalogo(argumentos.model)
    origem = Path(argumentos.source)
    if argumentos.release is not None:
        if argumentos.record or argumentos.weights is not None:
            raise SystemExit("--release cannot be combined with --record or --weights")
        from . import release
        return release.montar_release(modelo["id"], origem, PASTA_KERNELS_PADRAO / modelo["id"],
                                      Path(argumentos.release), argumentos.tag or f"engine-{modelo['id']}-v1")
    if argumentos.tag is not None:
        raise SystemExit("--tag needs --release")
    if argumentos.record:
        if argumentos.weights is not None:
            raise SystemExit("--weights cannot be combined with --record")
        return pacote.registrar_artefatos(modelo["id"], origem)
    pasta_pesos = argumentos.weights if argumentos.weights is not None else pasta_pesos_raiz() / modelo["id"]
    return pacote.instalar_pacote(modelo["id"], origem, PASTA_KERNELS_PADRAO / modelo["id"],
                                  pasta_pesos, modelo=modelo)


def escolher_modelo_servido(
    ensaio: bool,
    *,
    modo_eco: bool = False,
    aplicar_potencia_sistema: bool = False,
    no_npu: bool = False,
    force_npu: bool = False,
) -> str:
    """Escolhe o modelo do `serve` sem `--model`: o do residente vivo ou, sem residente, o do menu, já carregado.

    @param ensaio Verdadeiro com `--dry-run`: não sobe o residente.
    @param modo_eco Verdadeiro com `--eco-mode` (exige motor suportado).
    @param no_npu Verdadeiro com `--no-npu` (sobe o residente sem NPU).
    @param force_npu Verdadeiro com `--force-npu` (força NPU mesmo em firmware/FCLK afetado).
    @return str Id do modelo a servir.
    @throws SystemExit Os de `escolher_modelo_baixado` e `validar_politica_npu_modelo`; sem residente vivo no
            `--dry-run`; sem terminal interativo para perguntar o modo; resposta de modo fora da lista; falha ao subir
            o residente.
    @llmdoc Com o residente vivo, serve o modelo do registro dele, respeitando `sem_npu` do residente vivo (os conflitos
            de `--no-npu`/`--force-npu` e reexibição de banner ocorrem em `configuracao_do_modelo`). Sem residente,
            escolhe o modelo por `escolher_modelo_baixado`, resolve `sem_npu` (incluindo fallback automático BIOS/FCLK),
            pergunta o modo quando cabível e sobe o residente repassando `--no-npu`/`--force-npu`/`--eco-mode`.
    """
    from . import pacote, seguranca_npu
    _, dados_reg = _resolver_registro_residente_modelo(None)
    if dados_reg is not None:
        modelo_id = dados_reg["modelo"]
        modelo_vivo = modelo_por_id(modelo_id)
        estado_reg = dados_reg.get("estado") or {}
        res_sem_npu = bool(
            dados_reg.get("sem_npu")
            or estado_reg.get("sem_npu")
            or (estado_reg.get("npu_xrt_disponivel") is False)
        )
        if modo_eco:
            if res_sem_npu:
                raise SystemExit("--eco-mode cannot be combined with --no-npu (the running resident was loaded without NPU)")
            validar_modo_eco_modelo(modelo_vivo)
            if estado_reg.get("gdn_mxfp4_modo", 0) == 0 and not eco_aceita_modo_normal(modelo_vivo):
                raise SystemExit(
                    f"the running resident loaded {modelo_id} in normal mode (gdn_mxfp4=0); --eco-mode requires --fast "
                    f"on {modelo_id}. Run: napkin resident --stop && napkin serve --model {modelo_id} --eco-mode"
                )
        if not res_sem_npu:
            validar_politica_npu_modelo(modelo_vivo, pacote.molde_do_modelo(modelo_vivo),
                                        estado_residente=estado_reg)
        print(f"Serving {modelo_id}, the model loaded in the running resident", flush=True)
        return modelo_id
    if ensaio:
        raise SystemExit("no resident is running: start one with 'napkin resident' (or run 'napkin serve' without "
                         "--dry-run to choose a model and load it)")
    modelo = escolher_modelo_baixado()
    if modo_eco:
        validar_modo_eco_modelo(modelo)
    sem_npu_menu, _ = seguranca_npu.resolver_modo_sem_npu_subida(
        no_npu=no_npu, force_npu=force_npu, modo_eco=modo_eco, emitir_aviso=False
    )
    if not sem_npu_menu:
        validar_politica_npu_modelo(modelo, pacote.molde_do_modelo(modelo))
    opcoes = ["resident", "--model", modelo["id"]]
    if modo_eco:
        opcoes.append("--eco-mode")
        if aplicar_potencia_sistema:
            opcoes.append("--apply-system-power")
    if no_npu:
        opcoes.append("--no-npu")
    elif force_npu:
        opcoes.append("--force-npu")
    if modo_eco and not eco_aceita_modo_normal(modelo):
        opcoes.append("--fast")
    elif modelo.get("fast_mode") is not None:
        if not sys.stdin.isatty():
            dica_nonpu = " --no-npu" if no_npu else ""
            raise SystemExit(f"no resident is running: start one with 'napkin resident --model {modelo['id']}{dica_nonpu}' "
                             "(add --fast for the fast mode)")
        print("Mode:\n  1. fast\n  2. normal")
        resposta = input("Mode [1]: ").strip() or "1"
        if resposta not in ("1", "2"):
            raise SystemExit(f"'{resposta}' is not in the list: run again and type 1 or 2")
        if resposta == "1":
            opcoes.append("--fast")
    codigo = resident(montar_argumentos().parse_args(opcoes))
    if codigo != 0:
        raise SystemExit(f"the resident did not start (code {codigo})")
    return modelo["id"]


USO_VAGAS = {1: "one client at a time (e.g. Claude Code): fastest decode per request",
             2: "two clients at the same time",
             4: "several clients: highest total throughput, each request is slower"}
"""Frase de uso de cada número de vagas no menu do `serve` sem `--model`."""


def _ler_dados_registro_memoria(modelo_id: str | None) -> dict:
    """Lê o dicionário de registro do residente para consulta de `estado.pronto.livre_GPU`, tolerando registros sintéticos.

    @param modelo_id Identificador do modelo (ou `None` para o residente ativo padrão).
    @return dict Conteúdo JSON do registro localizado (`<modelo_id>.json` vivo ou `compartilhado.json`).
    @throws FileNotFoundError Se nenhum arquivo de registro candidato existir.
    @throws SystemExit Se um registro com `identidade_servidor_controle` estiver corrompido.
    """
    from . import residente as modulo_residente

    legado = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    candidatos: list[Path] = []
    if modelo_id:
        try:
            candidatos.append(modulo_residente.caminho_registro_modelo(PASTA_DADOS_RESIDENTE, modelo_id))
        except ValueError:
            pass
    if legado not in candidatos:
        candidatos.append(legado)

    for arq in candidatos:
        if not arq.is_file():
            continue
        bruto = json.loads(arq.read_text(encoding="utf-8"))
        if isinstance(bruto, dict) and "identidade_servidor_controle" not in bruto:
            return bruto
    caminho_reg, dados = _resolver_registro_residente_modelo(modelo_id)
    if dados is not None:
        return dados
    return json.loads(caminho_reg.read_text(encoding="utf-8"))


def perguntar_vagas(modelo_id: str) -> int:
    """Pergunta as vagas do `serve` sem `--model`, oferecendo só as que cabem na memória livre.

    @param modelo_id Id do modelo já carregado no residente vivo.
    @return int Vagas escolhidas (Enter = 1, ou a menor que cabe).
    @throws SystemExit Nenhuma quantidade de vagas cabe; resposta fora da lista.
    @llmdoc "Cabe" é o mesmo critério do `serve` (`pacote.escolher_combinacao_com_kv` com `kv_cache=None`, aceitando
            fallback automático para `fp8` quando `bf16` não cabe). O contexto segue automático: o maior que cabe com
            as vagas escolhidas.
    """
    from . import pacote
    molde = pacote.molde_do_modelo(modelo_por_id(modelo_id))
    dados = _ler_dados_registro_memoria(modelo_id)
    livre_gpu = ((dados.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
    if not isinstance(livre_gpu, int):
        raise SystemExit("the resident registry has no free GPU memory (estado.pronto.livre_GPU): restart the "
                         "resident with this version")
    livre_host = memoria_host_livre()
    cabem = []
    for vagas in sorted({v for v, _ in pacote.combinacoes_medidas(molde)}):
        try:
            pacote.escolher_combinacao_com_kv(molde, vagas, None, livre_gpu, livre_host, kv_cache=None)
        except SystemExit:
            continue
        cabem.append(vagas)
    if not cabem:
        raise SystemExit(f"no slot count of {modelo_id} fits the free memory of this machine now")
    print("Slots:")
    for numero, vagas in enumerate(cabem, start=1):
        print(f"  {numero}. {vagas} - {USO_VAGAS.get(vagas, '')}")
    resposta = input("Slots [1]: ").strip() or "1"
    if not resposta.isdigit() or not 1 <= int(resposta) <= len(cabem):
        raise SystemExit(f"'{resposta}' is not in the list: run again and type a number from 1 to {len(cabem)}")
    return cabem[int(resposta) - 1]


def perguntar_kv_cache(modelo_id: str | None = None, vagas: int | None = None) -> str:
    """Pergunta o formato do KV cache do `serve` sem `--model`, respeitando `kv_cache_padrao` e a memória livre.

    @param modelo_id Id do modelo escolhido (quando informado, consulta o molde para padrões e formatos aceitos).
    @param vagas Vagas escolhidas no menu anterior (quando informadas, filtra formatos que cabem na memória livre).
    @return str Formato selecionado (`"bf16"` ou `"fp8"`).
    @throws SystemExit Resposta fora da lista.
    @llmdoc Quando o molde aceita apenas um formato (ex.: `mistral-5-nano`, nativo `fp8`), devolve-o direto sem
            oferecer `bf16`. Quando apenas um dos formatos suportados cabe na memória livre para `vagas` (ex.: `fp8` em
            APUs de 48 GB), seleciona-o automaticamente sem oferecer opção que falharia em seguida.
    """
    from . import pacote
    from . import residente as modulo_residente
    molde = pacote.molde_do_modelo(modelo_por_id(modelo_id)) if modelo_id else {}
    suportados = pacote.kv_caches_suportados(molde) if molde else ("bf16", "fp8")
    padrao = pacote.kv_cache_padrao(molde) if molde else "bf16"
    if len(suportados) == 1:
        etiqueta = f" (native for {modelo_id})" if modelo_id else ""
        print(f"KV cache: {suportados[0]}{etiqueta}")
        return suportados[0]
    ordenadas = (padrao,) + tuple(k for k in suportados if k != padrao)
    if molde and vagas is not None:
        try:
            dados_reg = _ler_dados_registro_memoria(modelo_id)
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError, SystemExit):
            dados_reg = None
        if isinstance(dados_reg, dict):
            livre_gpu = ((dados_reg.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
            if isinstance(livre_gpu, int):
                livre_host = memoria_host_livre()
                cabem_kv = []
                for fmt in ordenadas:
                    try:
                        pacote.escolher_combinacao_com_kv(molde, vagas, None, livre_gpu, livre_host, kv_cache=fmt)
                    except SystemExit:
                        continue
                    cabem_kv.append(fmt)
                if len(cabem_kv) == 1:
                    print(f"KV cache: {cabem_kv[0]} (required to fit free memory)")
                    return cabem_kv[0]
                if cabem_kv:
                    ordenadas = tuple(cabem_kv)
    descricoes = {
        "bf16": "bit-exact",
        "fp8": "less KV memory, speed not measured",
    }
    linhas = ["KV cache:"]
    for idx, formato in enumerate(ordenadas, start=1):
        sufixo = " (default)" if idx == 1 else ""
        linhas.append(f"  {idx}. {formato} - {descricoes.get(formato, formato)}{sufixo}")
    print("\n".join(linhas))
    resposta = input("KV cache [1]: ").strip() or "1"
    if not resposta.isdigit() or not 1 <= int(resposta) <= len(ordenadas):
        raise SystemExit(f"'{resposta}' is not in the list: run again and type a number from 1 to {len(ordenadas)}")
    return ordenadas[int(resposta) - 1]


def exigir_pacote_servidor() -> None:
    """Confere que o pacote do servidor HTTP está instalado neste Python.

    @return None
    @throws SystemExit Pacote ausente, com o comando do instalador.
    @llmdoc Falta em quem atualizou o clone com `git pull` e não rodou o instalador de novo. Só procura o pacote, sem
            importá-lo.
    """
    if importlib.util.find_spec(PACOTE_SERVIDOR) is not None:
        return
    instalador = RAIZ / "installer" / ("install.ps1" if eh_windows() else "install.sh")
    raise SystemExit("the llm-http-server package is not installed in this Python environment; "
                     f"run the installer again: {instalador}")


class _SinalEncerramentoServe(BaseException):
    """Interrupção controlada de `SIGTERM` em `napkin serve` antes ou fora do laço HTTP, acionando o `finally`.

    @llmdoc Capturada na fronteira de `_servir_modelos` para devolver código `0` após descarregar os residentes.
    """


def serve(argumentos: argparse.Namespace) -> int:
    """Sobe o servidor HTTP com as opções traduzidas.

    @param argumentos Opções de `napkin serve`.
    @return int Código de saída do servidor, ou 0 no `--dry-run`.
    @throws SystemExit Sem o pacote do servidor HTTP (`exigir_pacote_servidor`, menos no `--dry-run`), sem o módulo do
            servidor, ou pelas conferências de `configuracao_do_modelo`.
    @llmdoc Fica em primeiro plano até Ctrl+C ou SIGTERM. O servidor roda neste processo, sobre o
            `CoordenadorMultimodelo`, que carrega, troca e descarrega modelos pelo painel, pelo `/chat` ou por
            `POST /api/model/load`. Sem modelo na linha de comando, serve os que já estão na memória e, sem nenhum, os do
            menu (`escolher_modelo_servido`); num terminal interativo, o menu pergunta ainda as vagas (sem `--slots` nem
            `--context`) e o KV cache (sem `--kv-cache`). Com `--lemonade`, ativa automaticamente
            `--stop-resident-on-exit`, mantém bind `127.0.0.1` por padrão e aceita `--auto-pull` para baixar pesos/motor
            ausentes antes da carga. Nesse modo, `--context` é o mínimo: sobe o menor perfil do modelo que o comporta. `--engine-config`, `--simulated` e `--dry-run` são do servidor de um motor só
            (`napkin.server`): o ensaio monta a configuração do modelo já na memória e mostra a linha de comando que a
            serve.
    """
    modo_lemonade = bool(getattr(argumentos, "lemonade", False))
    if modo_lemonade:
        argumentos.stop_resident_on_exit = True
    if not argumentos.dry_run:
        exigir_pacote_servidor()
        if not argumentos.motor_simulado:
            from . import memoria_unificada
            memoria_unificada.exigir_modo_memoria_unificada(comando="napkin serve")
    usa_eco = bool(getattr(argumentos, "eco_mode", False))
    aplicar_potencia_sistema = bool(getattr(argumentos, "apply_system_power", False))
    pediu_no_npu = bool(getattr(argumentos, "no_npu", False))
    pediu_force_npu = bool(getattr(argumentos, "force_npu", False))
    usa_auto_pull = bool(getattr(argumentos, "auto_pull", False))
    if aplicar_potencia_sistema and not usa_eco:
        raise SystemExit("--apply-system-power requires --eco-mode (for example: napkin serve --eco-mode --apply-system-power)")
    if pediu_no_npu and pediu_force_npu:
        raise SystemExit("use only one of --no-npu and --force-npu at a time")
    if usa_eco and pediu_no_npu:
        raise SystemExit(
            "--eco-mode cannot be combined with --no-npu (--eco-mode requires ~1 W XDNA 2 NPU prefill offload)"
        )
    if usa_eco and (argumentos.motor_configuracao is not None or argumentos.motor_simulado):
        raise SystemExit("--eco-mode cannot be combined with --engine-config or --simulated")
    if usa_auto_pull and (argumentos.motor_configuracao is not None or argumentos.motor_simulado):
        raise SystemExit("--auto-pull cannot be combined with --engine-config or --simulated")
    modelos = list(argumentos.modelos_posicionais)
    if argumentos.modelo_servido and argumentos.modelo_servido not in modelos:
        modelos.insert(0, argumentos.modelo_servido)
    if argumentos.dry_run or argumentos.motor_configuracao is not None or argumentos.motor_simulado:
        return _servir_um_motor(argumentos, modelos)
    if not modelos:
        if modo_lemonade:
            raise SystemExit("--lemonade requires a model name (for example: napkin serve Qwen4-35B-A3B-NAPKIN --lemonade)")
        if argumentos.contexto is not None or argumentos.no_memory_check or argumentos.kv_pool is not None or argumentos.yarn:
            raise SystemExit("--context, --kv-pool, --yarn and --no-memory-check need the name of the model")
        modelos = _modelos_sem_nome(argumentos)
    if len(modelos) > 1 and (argumentos.kv_pool is not None or argumentos.no_memory_check):
        raise SystemExit("--kv-pool and --no-memory-check work with one model: with more, the memory is divided among them")
    if usa_auto_pull:
        from . import lemonade as modulo_lemonade

        os.environ[variantes.VARIAVEL_CATALOGO] = str(variantes.escrever_variantes())
        modulo_lemonade.garantir_modelos_auto_pull(modelos)
    return _servir_modelos(argumentos, modelos)


def _modelos_sem_nome(argumentos: argparse.Namespace) -> list[str]:
    """Modelos do `serve` sem nome nenhum: os que já estão na memória ou, sem nenhum, o do menu, já carregado.

    @param argumentos Opções de `napkin serve`; o menu preenche `vagas` e `kv_cache`.
    @return list[str] Ids do catálogo.
    @throws SystemExit As de `escolher_modelo_servido`, `perguntar_vagas` e `perguntar_kv_cache`.
    """
    from . import residente as modulo_residente
    vivos = list(modulo_residente.consultar_residentes_vivos(PASTA_DADOS_RESIDENTE))
    if len(vivos) > 1:
        return vivos
    modelo = escolher_modelo_servido(
        False,
        modo_eco=bool(argumentos.eco_mode),
        aplicar_potencia_sistema=bool(getattr(argumentos, "apply_system_power", False)),
        no_npu=bool(argumentos.no_npu),
        force_npu=bool(argumentos.force_npu),
    )
    if sys.stdin.isatty():
        if argumentos.vagas is None:
            argumentos.vagas = perguntar_vagas(modelo)
        if argumentos.kv_cache is None:
            argumentos.kv_cache = perguntar_kv_cache(modelo, argumentos.vagas)
    return [modelo]


def _servir_modelos(argumentos: argparse.Namespace, modelos: list[str]) -> int:
    """Carrega os modelos que faltam e serve todos neste processo, até Ctrl+C.

    @param argumentos Opções de `napkin serve`.
    @param modelos Um ou mais modelos.
    @return int Código de saída do servidor.
    @throws SystemExit Opção HTTP recusada, modelo desconhecido, outro modelo na memória fora da lista (ou outro
            servidor HTTP ativo no modo `--lemonade`), falha na carga, ou modelo que não saiu da memória no fim, com
            código 1. O erro ou o código com que o servidor já saía prevalece sobre este.
    @llmdoc A política HTTP é conferida antes de os pesos ocuparem a GPU; o `run` a confere de novo. No `finally`,
            ignora temporariamente `SIGTERM` e `SIGINT` durante a limpeza (restaurando ambos os tratadores originais ao
            fim), preserva os residentes quando a parada partiu de `encerrar_para_atualizacao` (`napkin update`) e
            delega o encerramento exclusivamente a `coordenador.encerrar` para jamais tocar residentes estrangeiros em
            recusas de subida. Se o servidor não chegou a atender, só saem da memória os modelos que este comando carregou.
    """
    # O catálogo do servidor lê daqui as variantes importadas, também as que chegarem com ele no ar.
    os.environ[variantes.VARIAVEL_CATALOGO] = str(variantes.escrever_variantes())
    from llm_http_server.app import ServerOptions, run
    from llm_http_server.contract import Composition
    from llm_http_server.core.security import Policy, PolicyError, load_token
    from . import residente as modulo_residente
    from .coordenador_multimodelo import CoordenadorMultimodelo, normalizar_especificacao_modelo
    from .estado_atualizacao import EstadoIndeterminado, anunciar_subida, registrar_servidor, servidores_http_ativos
    from .server.__main__ import BANCO_PADRAO, MARCA, ControladorAtualizavel, leitores_de_metricas

    opcoes = ServerOptions(
        port=argumentos.porta, address=argumentos.endereco, allow_external=argumentos.permitir_externo,
        hosts=argumentos.hosts_permitidos, origins=argumentos.origens_permitidas, token_file=argumentos.arquivo_token,
        allow_no_token=argumentos.permitir_sem_token, database=argumentos.banco or str(PASTA_SERVIDOR / BANCO_PADRAO),
        quiet=argumentos.silencioso)
    try:
        Policy.create(opcoes.address, opcoes.allow_external, opcoes.hosts, opcoes.origins,
                      load_token(opcoes.token_file, MARCA.token_variables), opcoes.allow_no_token, MARCA.token_variables)
    except PolicyError as erro:
        raise SystemExit(str(erro)) from None

    parar_residentes_na_saida = bool(
        getattr(argumentos, "stop_resident_on_exit", False) or getattr(argumentos, "lemonade", False)
    )
    aplicar_potencia_na_saida = bool(getattr(argumentos, "apply_system_power", False))
    modo_lemonade = bool(getattr(argumentos, "lemonade", False))
    controlador_ref: list[ControladorAtualizavel] = []
    codigo_servidor: int | None = None
    sigterm_anterior = None
    instalou_sigterm = False
    if (parar_residentes_na_saida or aplicar_potencia_na_saida) and hasattr(signal, "SIGTERM"):
        try:
            def _tratar_sigterm_serve(_sinal, _quadro) -> None:
                """Solicita parada graciosa ao controle HTTP ou interrompe antes do bind para acionar o `finally`.

                @param _sinal Número do sinal recebido (`SIGTERM`).
                @param _quadro Quadro de execução atual (ignorado).
                @return None
                @throws _SinalEncerramentoServe Quando o controle HTTP ainda não foi vinculado.
                @llmdoc Garante saída ordenada com código `0` e execução do bloco `finally` de `_servir_modelos`.
                """
                if controlador_ref and controlador_ref[0]._controle is not None:
                    controlador_ref[0]._controle.request_stop(0)
                    return
                raise _SinalEncerramentoServe()

            sigterm_anterior = signal.signal(signal.SIGTERM, _tratar_sigterm_serve)
            instalou_sigterm = True
        except ValueError:
            instalou_sigterm = False

    coordenador = CoordenadorMultimodelo(pasta_dados_residente=PASTA_DADOS_RESIDENTE, pasta_dados_motor=PASTA_DADOS_MOTOR,
                                         pasta_kernels=PASTA_KERNELS_PADRAO)
    try:
        with contextlib.ExitStack() as pilha:
            with contextlib.suppress(EstadoIndeterminado, OSError):  # `registrar_servidor` falha igual, e avisa.
                pilha.enter_context(anunciar_subida(RAIZ))
            try:
                from .coordenador_multimodelo import validar_contrato_llm_http_server
                validar_contrato_llm_http_server()
                pedidos = {normalizar_especificacao_modelo(m).modelo_id for m in modelos}
                if modo_lemonade and argumentos.contexto is not None and len(pedidos) == 1:
                    from .lemonade import contexto_oferecido
                    argumentos.contexto = contexto_oferecido(
                        next(iter(pedidos)), argumentos.contexto, vagas=argumentos.vagas, kv_cache=argumentos.kv_cache,
                        usar_yarn=bool(argumentos.yarn))
                fora = [m for m in modulo_residente.consultar_residentes_vivos(PASTA_DADOS_RESIDENTE) if m not in pedidos]
                if fora:
                    if modo_lemonade:
                        try:
                            outros_http = servidores_http_ativos(RAIZ, ignorar_pid=os.getpid())
                        except (EstadoIndeterminado, OSError) as erro:
                            raise SystemExit(
                                f"cannot verify active NAPKIN HTTP servers before unloading {', '.join(fora)}: {erro}"
                            ) from None
                        if outros_http:
                            pids_ativos = ", ".join(
                                str((srv.get("identidade") or srv.get("dono") or {}).get("PID", "?"))
                                for srv in outros_http
                            )
                            raise SystemExit(
                                f"refusing to unload {', '.join(fora)} in --lemonade mode while another NAPKIN HTTP "
                                f"server is active (PID {pids_ativos}); stop the other server first or serve the "
                                "models together"
                            )
                        for mod_fora in fora:
                            modulo_residente.parar_residente(PASTA_DADOS_RESIDENTE, modelo_id=mod_fora)
                    else:
                        raise SystemExit(
                            f"{', '.join(fora)} is also in memory: add it to the command to serve it too, or unload it with "
                            f"'napkin resident --stop --model {fora[0]}'"
                        )
                roteador = coordenador.iniciar(
                    modelos, modo_eco=bool(argumentos.eco_mode),
                    aplicar_potencia_sistema=bool(getattr(argumentos, "apply_system_power", False)),
                    kv_cache=argumentos.kv_cache, vagas=argumentos.vagas,
                    contexto=argumentos.contexto, usar_yarn=bool(argumentos.yarn), kv_pool=argumentos.kv_pool,
                    kv_preguicoso=bool(getattr(argumentos, "kv_lazy", False)),
                    conferir_memoria=not argumentos.no_memory_check, no_npu=bool(argumentos.no_npu),
                    force_npu=bool(argumentos.force_npu))
            except (ValueError, RuntimeError) as erro:
                raise SystemExit(str(erro)) from None
            controlador = ControladorAtualizavel(coordenador.perfis_catalogo, roteador.stop_loads)
            controlador_ref.append(controlador)
            argumentos.vagas = None  # As vagas são de cada modelo, e não das opções HTTP do registro.
            opcoes_http = argv_servidor(argumentos)[3:]
            if getattr(argumentos, "lemonade", False):
                opcoes_http.append("--lemonade")
                if getattr(argumentos, "auto_pull", False):
                    opcoes_http.append("--auto-pull")
            elif getattr(argumentos, "auto_pull", False):
                opcoes_http.append("--auto-pull")
            if getattr(argumentos, "stop_resident_on_exit", False) and "--lemonade" not in opcoes_http:
                opcoes_http.append("--stop-resident-on-exit")
            try:
                pilha.enter_context(registrar_servidor(
                    RAIZ, opcoes_http,
                    argparse.Namespace(host=opcoes.address, port=opcoes.port, allowed_hosts=opcoes.hosts,
                                       token_file=opcoes.token_file), controlador, coordenador))
            except (EstadoIndeterminado, OSError, ValueError, KeyError) as erro:
                print(f"napkin: could not register HTTP for automatic updates: {erro}", file=sys.stderr, flush=True)
            codigo_servidor = run(
                Composition(brand=MARCA, engine=roteador, switch=controlador, readers=leitores_de_metricas()), opcoes)
            return codigo_servidor
    except _SinalEncerramentoServe:
        return 0
    finally:
        protegeu_sigterm = False
        if instalou_sigterm:
            try:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                protegeu_sigterm = True
            except ValueError:
                protegeu_sigterm = False
        elif hasattr(signal, "SIGTERM"):
            try:
                sigterm_anterior = signal.signal(signal.SIGTERM, signal.SIG_IGN)
                protegeu_sigterm = True
            except ValueError:
                protegeu_sigterm = False
        sigint_anterior = None
        protegeu_sigint = False
        if hasattr(signal, "SIGINT"):
            try:
                sigint_anterior = signal.signal(signal.SIGINT, signal.SIG_IGN)
                protegeu_sigint = True
            except ValueError:
                protegeu_sigint = False
        try:
            parar_efetivo = bool(
                parar_residentes_na_saida
                and not (controlador_ref and controlador_ref[0].encerrado_para_atualizacao)
            )
            coordenador.manter_reaproveitados = not (controlador_ref and controlador_ref[0].atendeu(codigo_servidor))
            falha_parada = False
            try:
                coordenador.encerrar(parar_residentes=parar_efetivo)
            except RuntimeError as erro:
                falha_parada = True
                with contextlib.suppress(OSError, ValueError):
                    print(f"napkin: {erro}", file=sys.stderr, flush=True)
        finally:
            if protegeu_sigint:
                signal.signal(signal.SIGINT, sigint_anterior)
            if protegeu_sigterm or instalou_sigterm:
                with contextlib.suppress(ValueError):
                    signal.signal(signal.SIGTERM, sigterm_anterior)
        em_curso = sys.exc_info()[1]
        if falha_parada and (em_curso is None or (isinstance(em_curso, SystemExit) and not em_curso.code)):
            raise SystemExit(codigo_servidor or 1)


def _servir_um_motor(argumentos: argparse.Namespace, modelos: list[str]) -> int:
    """Sobe o servidor de um motor só (`napkin.server`): `--engine-config`, `--simulated`, ou o ensaio de um modelo.

    @param argumentos Opções de `napkin serve`.
    @param modelos Modelos da linha de comando.
    @return int Código de saída do servidor, ou 0 no `--dry-run`.
    @throws SystemExit Opção sem uso aqui, ou as de `configuracao_do_modelo`.
    @llmdoc Repassa `--stop-resident-on-exit` ao processo filho `napkin.server`, que encerra apenas o residente do
            modelo aberto e respeita paradas de atualização (`encerrar_para_atualizacao`).
    """
    if modelos and (argumentos.motor_configuracao is not None or argumentos.motor_simulado):
        raise SystemExit("--engine-config and --simulated serve one engine of their own: do not name a model")
    if len(modelos) > 1:
        raise SystemExit("--dry-run shows the command line of one model")
    if not modelos and argumentos.motor_configuracao is None and not argumentos.motor_simulado:
        modelos = [escolher_modelo_servido(
            True,
            modo_eco=bool(argumentos.eco_mode),
            aplicar_potencia_sistema=bool(getattr(argumentos, "apply_system_power", False)),
            no_npu=bool(argumentos.no_npu),
            force_npu=bool(argumentos.force_npu),
        )]
    if modelos:
        modelo = modelos[0]
        if all(m["id"] != modelo for m in todos_modelos()):
            from .coordenador_multimodelo import normalizar_especificacao_modelo
            # O nome público de uma variante importada se resolve pelo mesmo arquivo do serviço.
            os.environ[variantes.VARIAVEL_CATALOGO] = str(variantes.escrever_variantes())
            try:
                modelo = normalizar_especificacao_modelo(modelo).modelo_id
            except ValueError as erro:
                raise SystemExit(str(erro)) from None
        argumentos.modelo_servido = modelo
        argumentos.motor_configuracao, argumentos.vagas = configuracao_do_modelo(
            modelo, argumentos.vagas, argumentos.contexto, not argumentos.no_memory_check, kv_cache=argumentos.kv_cache,
            no_npu=bool(argumentos.no_npu), kv_pool=argumentos.kv_pool, usar_yarn=bool(argumentos.yarn),
            modo_eco=bool(argumentos.eco_mode), force_npu=bool(argumentos.force_npu),
            garantir_fclk_linux=not bool(argumentos.dry_run),
            kv_preguicoso=bool(getattr(argumentos, "kv_lazy", False)))
    elif (argumentos.contexto is not None or argumentos.no_memory_check or argumentos.kv_cache is not None
          or argumentos.kv_pool is not None or argumentos.yarn):
        raise SystemExit("--context, --kv-cache, --kv-pool, --yarn and --no-memory-check need the name of the model")
    from .estado_atualizacao import ambiente_servidor
    argv_filho = argv_servidor(argumentos)
    parar_na_saida = bool(
        getattr(argumentos, "stop_resident_on_exit", False) or getattr(argumentos, "lemonade", False)
    )
    if parar_na_saida and not argumentos.motor_simulado:
        argv_filho.append("--stop-resident-on-exit")
    return executar_ou_mostrar(
        argv_filho,
        PASTA_SERVIDOR.joinpath(*MODULO_SERVIDOR.split("."), "__main__.py"),
        "the HTTP server is not in this package yet",
        PASTA_SERVIDOR,
        argumentos.dry_run,
        ambiente=None if argumentos.dry_run else ambiente_servidor(RAIZ),
    )


def importar(argumentos: argparse.Namespace) -> int:
    """Converte e registra uma variante de um modelo do catálogo.

    @param argumentos Opções de `napkin import`.
    @return int Código de saída.
    @throws SystemExit As de `importar.importar`.
    """
    from .importar import importar as executar
    return executar(argumentos)


def build(argumentos: argparse.Namespace) -> int:
    """Compila o motor de um modelo e instala a saída em `kernels/<id>`.

    @param argumentos Opções (`model`, `--dry-run`, `--yes`).
    @return int 0 com o build instalado, ou com os argv impressos no `--dry-run`.
    @throws SystemExit Modelo desconhecido, ferramenta ausente ou falha de compilação.
    @llmdoc O módulo `build` é importado aqui, só quando o subcomando roda.
    """
    from . import build as modulo_build
    return modulo_build.build(argumentos.model, argumentos.dry_run, argumentos.yes)


@dataclass
class Resultado:
    """Resultado de uma conferência do `doctor`.

    @llmdoc `estado` é "ok", "warn" ou "fail"; `correcao` diz o que ajustar quando não está ok.
    """

    nome: str
    estado: str
    mensagem: str
    correcao: str = ""


def powershell(comando: str) -> str:
    """Executa um comando PowerShell e devolve a saída.

    @param comando Script PowerShell.
    @return str Saída padrão sem espaços nas pontas.
    @throws RuntimeError Se o PowerShell não existir ou o comando sair com erro.
    @llmdoc Sem perfil e com política Bypass só para este processo; não grava nada. No WSL2 roda o PowerShell do Windows,
            mesmo quando o PATH do shell não inclui as pastas dele.
    """
    no_wsl = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    executavel = shutil.which("powershell") or shutil.which("powershell.exe") or shutil.which(no_wsl)
    if executavel is None:
        raise RuntimeError("PowerShell not found: NAPKIN runs on Windows 11")
    saida = subprocess.run([executavel, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", comando],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", check=False)
    if saida.returncode != 0:
        raise RuntimeError(f"PowerShell failed ({saida.returncode}): {saida.stderr.strip()}")
    return saida.stdout.strip()


def powershell_json(comando: str):
    """Executa um comando PowerShell e decodifica a saída como JSON.

    @param comando Script cuja saída passa por `ConvertTo-Json`.
    @return Any Valor decodificado, ou None sem saída.
    @throws RuntimeError Se o comando falhar.
    @throws json.JSONDecodeError Se a saída não for JSON.
    @llmdoc Profundidade 4, suficiente para os objetos CIM usados aqui.
    """
    texto = powershell(f"{comando} | ConvertTo-Json -Depth 4 -Compress")
    return json.loads(texto) if texto else None


def como_lista(valor) -> list:
    """Normaliza o JSON do PowerShell (objeto único ou lista) em lista.

    @param valor Valor decodificado.
    @return list Lista vazia para None, lista de um item para objeto.
    @llmdoc O ConvertTo-Json devolve objeto quando há um só item.
    """
    if valor is None:
        return []
    return valor if isinstance(valor, list) else [valor]


def versao(texto: str) -> tuple[int, ...]:
    """Converte "32.0.32029.2010" numa tupla comparável.

    @param texto Versão com pontos.
    @return tuple[int, ...] Partes numéricas.
    @throws ValueError Se alguma parte não for número.
    @llmdoc Usada para comparar versões de driver com as mínimas testadas.
    """
    return tuple(int(parte) for parte in texto.split("."))


def conferir_windows() -> Resultado:
    """Confere o sistema operacional (Windows 11 ou Linux).

    @return Resultado Ok em Windows 11 (>= build 22000) ou Linux; falha em Windows 10 ou SO não suportado.
    @llmdoc Windows lê Win32_OperatingSystem; Linux lê `/etc/os-release` e `os.uname().release`.
    """
    if not eh_windows():
        if sys.platform.startswith("linux"):
            nome = "Linux"
            os_rel = Path("/etc/os-release")
            if os_rel.is_file():
                for linha in os_rel.read_text(encoding="utf-8", errors="replace").splitlines():
                    if linha.startswith("PRETTY_NAME="):
                        nome = linha.split("=", 1)[1].strip().strip('"')
                        break
            return Resultado("OS", "ok", f"{nome} (kernel {os.uname().release})")
        return Resultado("OS", "fail", f"unsupported platform {sys.platform}", "Run NAPKIN on Windows 11 or Linux.")
    so = powershell_json("Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber")
    build = int(so["BuildNumber"])
    if build < BUILD_WINDOWS_MINIMO:
        return Resultado("Windows", "fail", f"{so['Caption']} build {build}", "NAPKIN needs Windows 11.")
    return Resultado("Windows", "ok", f"{so['Caption']} build {build}")


def conferir_gpu() -> Resultado:
    """Confere a iGPU RDNA 3.5 (`gfx1150`/`gfx1151`/`gfx1152`) e o driver de vídeo/KFD.

    @return Resultado Falha sem GPU RDNA 3.5 suportada; aviso com driver mais antigo que o testado.
    @llmdoc Windows lê `Win32_VideoController` (`8060S`, `8050S`, `890M`, `880M`, `860M`, `840M`); Linux lê `/dev/kfd`
            e `gfx_target_version` (`110500`, `110501`, `110502`) em `/sys/class/kfd/kfd/topology/nodes/*/properties`.
    """
    if not eh_windows():
        if not Path("/dev/kfd").exists():
            if Path("/dev/dxg").exists():
                return Resultado("GPU", "warn", "WSL2 GPU via /dev/dxg (no /dev/kfd)",
                                 "WSL2 works for development/testing; production Linux target is bare-metal amdgpu/ROCm (/dev/kfd).")
            return Resultado("GPU", "fail", "/dev/kfd not found",
                             "Run on bare-metal Linux with amdgpu/ROCm (/dev/kfd) and add your user to 'render' and 'video'.")
        nos = sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"))
        alvos = []
        for prop in nos:
            try:
                txt = prop.read_text(encoding="ascii", errors="replace")
            except OSError:
                continue
            for ln in txt.splitlines():
                if ln.startswith("gfx_target_version "):
                    ver = ln.split()[1]
                    if ver != "0":
                        alvos.append(ver)
        for ver_suportada, (_, descricao_gpu) in ALVOS_KFD_SUPORTADOS.items():
            if ver_suportada in alvos:
                return Resultado("GPU", "ok", f"{descricao_gpu} via /dev/kfd")
        encontrados = ", ".join(alvos) or "none"
        return Resultado("GPU", "fail",
                         f"supported RDNA 3.5 GPU (gfx1150/gfx1151/gfx1152) not found in KFD topology (found: {encontrados})",
                         "NAPKIN targets AMD Ryzen AI 300 / AI Max APUs (gfx1150, gfx1151, gfx1152).")
    adaptadores = como_lista(powershell_json(
        "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, PNPDeviceID"
    ))
    gpu = None
    alvo_gpu = None
    for marcador_pci, alvo_cand in IDS_PCI_GPUS_WINDOWS:
        gpu = next(
            (a for a in adaptadores if marcador_pci in str((a or {}).get("PNPDeviceID") or "").upper()),
            None,
        )
        if gpu is not None:
            alvo_gpu = alvo_cand
            break
    if gpu is None:
        for marcador, alvo_cand in GPUS_WINDOWS_SUPORTADAS:
            gpu = next((a for a in adaptadores if marcador in ((a or {}).get("Name") or "")), None)
            if gpu is not None:
                alvo_gpu = alvo_cand
                break
    if gpu is None:
        nomes = ", ".join((a or {}).get("Name") or "?" for a in adaptadores) or "none"
        return Resultado("GPU", "fail",
                         f"supported Radeon RDNA 3.5 GPU (8060S/8050S/8040S/890M/880M/860M/840M) not found (found: {nomes})",
                         "NAPKIN targets AMD Ryzen AI 300 / AI Max APUs (Radeon 8060S/8050S/8040S, 890M/880M, 860M/840M).")
    driver = gpu["DriverVersion"]
    nome_gpu = gpu.get("Name") or "AMD Radeon Graphics"
    etiqueta_gpu = f"{nome_gpu} ({alvo_gpu})" if alvo_gpu and not any(m in nome_gpu for m, _ in GPUS_WINDOWS_SUPORTADAS) else nome_gpu
    if versao(driver) < DRIVER_GPU_TESTADO:
        return Resultado("GPU", "warn", f"{etiqueta_gpu}, driver {driver}",
                         "Update the AMD graphics driver (tested: " + ".".join(map(str, DRIVER_GPU_TESTADO)) + ").")
    return Resultado("GPU", "ok", f"{etiqueta_gpu}, driver {driver}")


def conferir_npu() -> Resultado:
    """Confere a NPU, o driver dela e as proteções de firmware/FCLK da Strix Halo (`gfx1151`).

    @return Resultado No Windows, falha sem a NPU ou sem `xrt-smi`, aviso quando `AGESA StrixHaloPI-FP11 <= 1.0.0.2`
            desativa automaticamente a NPU na subida (ou quando o AGESA não pôde ser lido, mantendo a NPU ativa); no
            Linux, falha sem acesso ao dispositivo XDNA, aviso com firmware antigo, quando `PMFW < 10.100.8.0` está com
            `FCLK` fora de `manual` no topo sem regra `udev` gravável, ou quando `PMFW`/`AGESA` não puderam ser lidos sem
            root e o `FCLK` ainda não está travado em `2000 MHz`.
    @llmdoc Windows lê `Win32_PnPSignedDriver` priorizando `VEN_1022&DEV_17F0`, `System32\\AMD\\xrt-smi.exe` e
            `seguranca_npu.avaliar_seguranca_npu_plataforma()`; Linux varre `/sys/class/accel/accel*` pelo driver
            `amdxdna`, lê `fw_version` e confere `smc_fw_version` + `pp_dpm_fclk`.
    """
    from . import seguranca_npu

    if not eh_windows():
        achado_lnx = _localizar_npu_amdxdna_linux()
        dev_npu_lnx, fw_npu_lnx = achado_lnx if achado_lnx is not None else (
            DISPOSITIVO_NPU_LINUX,
            Path("/sys/class/accel/accel0/device/fw_version"),
        )
        if gpu_do_windows() and not dev_npu_lnx.exists():
            return Resultado("NPU", "fail", "WSL2 does not expose the AMD XDNA 2 NPU",
                             "Run NAPKIN on Windows or native Linux with the NPU driver (or pass --no-npu for GPU-only mode).")
        disponivel, motivo = npu_disponivel()
        diag_lnx = seguranca_npu.avaliar_seguranca_npu_plataforma(
            aguardar_estabilizacao_s=seguranca_npu.PRAZO_ESTABILIZACAO_FCLK_DOCTOR_S
        )
        suporte_npu = "Consult your hardware manufacturer or Linux distribution for NPU compatibility information."
        if disponivel:
            testado = ".".join(map(str, FIRMWARE_NPU_LINUX_TESTADO))
            dica = f"Minimum tested NPU firmware: {testado}. {suporte_npu}"
            try:
                texto_fw = fw_npu_lnx.read_text(encoding="ascii").strip()
                antigo = versao(texto_fw) < FIRMWARE_NPU_LINUX_TESTADO
            except (OSError, ValueError):
                return Resultado("NPU", "warn", f"{dev_npu_lnx}, unknown firmware version", dica)
            if antigo:
                return Resultado("NPU", "warn",
                                 f"{dev_npu_lnx}, firmware {texto_fw} is below the minimum tested version", dica)
            if diag_lnx.precisa_fixar_fclk_linux:
                mhz_txt = f"{diag_lnx.fclk_mhz_topo} MHz" if diag_lnx.fclk_mhz_topo else "top level"
                if diag_lnx.fclk_gravavel_linux:
                    return Resultado(
                        "NPU",
                        "ok",
                        f"{dev_npu_lnx}, firmware {texto_fw} (FCLK auto-pinned to {mhz_txt} on load, restored on unload)",
                    )
                return Resultado(
                    "NPU",
                    "warn",
                    f"{dev_npu_lnx}, firmware {texto_fw}; {diag_lnx.motivo_curto} "
                    f"(FCLK requires {mhz_txt}; sysfs not writable by current user)",
                    suporte_npu,
                )
            if diag_lnx.motivo_curto:
                return Resultado(
                    "NPU",
                    "warn",
                    f"{dev_npu_lnx}, firmware {texto_fw}; {diag_lnx.motivo_curto} (starting with NPU enabled)",
                    diag_lnx.correcao_recomendada,
                )
            return Resultado("NPU", "ok", f"{dev_npu_lnx}, firmware {texto_fw}")
        return Resultado(
            "NPU",
            "fail",
            f"NPU unavailable: {motivo}" + (f"; {diag_lnx.motivo_curto}" if diag_lnx.precisa_fixar_fclk_linux else ""),
            suporte_npu,
        )

    drivers = como_lista(powershell_json(
        "Get-CimInstance Win32_PnPSignedDriver | Where-Object { "
        "$_.DeviceID -like '*VEN_1022&DEV_17F0*' -or $_.DeviceName -eq 'NPU Compute Accelerator Device' "
        "} | Select-Object DeviceName, DriverVersion, DeviceID"
    ))
    escolhido_npu = next(
        (d for d in drivers if ID_PCI_NPU_WINDOWS in str((d or {}).get("DeviceID") or (d or {}).get("PNPDeviceID") or "").upper()),
        None,
    )
    if escolhido_npu is None:
        escolhido_npu = next(
            (d for d in drivers if (d or {}).get("DeviceName") == "NPU Compute Accelerator Device"),
            drivers[0] if drivers else None,
        )
    diag_win = seguranca_npu.avaliar_seguranca_npu_plataforma()
    dica_driver = (f"Tested AMD NPU driver: {'.'.join(map(str, DRIVER_NPU_TESTADO))}. "
                   "Consult your hardware manufacturer for NPU driver and XRT compatibility information.")
    if escolhido_npu is None:
        if diag_win.desativar_npu_automatico:
            return Resultado(
                "NPU",
                "warn",
                f"NPU disabled/absent; affected Strix Halo firmware detected ({diag_win.motivo_curto}) — "
                "NAPKIN starts automatically in GPU-only mode (--no-npu)",
                diag_win.correcao_recomendada,
            )
        return Resultado(
            "NPU",
            "fail",
            "AMD XDNA 2 NPU (VEN_1022&DEV_17F0 / NPU Compute Accelerator Device) not found",
            dica_driver,
        )
    driver = escolhido_npu.get("DriverVersion")
    xrt = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "AMD" / "xrt-smi.exe"
    if not xrt.exists():
        return Resultado("NPU", "fail", f"driver {driver}, but {xrt} is missing", dica_driver)
    if diag_win.desativar_npu_automatico:
        return Resultado(
            "NPU",
            "warn",
            f"driver {driver}, XRT present; auto-disabled at startup ({diag_win.motivo_curto})",
            diag_win.correcao_recomendada,
        )
    if diag_win.motivo_curto:
        return Resultado(
            "NPU",
            "warn",
            f"driver {driver}, XRT present; {diag_win.motivo_curto} (starting with NPU enabled)",
            diag_win.correcao_recomendada,
        )
    try:
        versao_driver = versao(driver)
    except (ValueError, TypeError, AttributeError):
        return Resultado("NPU", "warn", f"driver {driver!r} (unrecognized version), XRT present", dica_driver)
    if versao_driver < DRIVER_NPU_TESTADO:
        return Resultado("NPU", "warn", f"driver {driver} is below the tested version", dica_driver)
    return Resultado("NPU", "ok", f"driver {driver}, XRT present")


def gpu_do_windows() -> bool:
    """Diz se este Linux é um WSL2 que usa a GPU do Windows (`/dev/dxg`), sem driver `amdgpu` próprio (`/dev/kfd`)."""
    return _eh_wsl() and not Path("/dev/kfd").exists()


def ler_memoria() -> tuple[float, float] | None:
    """Memória da GPU e RAM física, em GB, ou None quando o WSL2 não consegue perguntar ao Windows.

    @return tuple[float, float] | None `(gpu, fisica)`.
    @throws RuntimeError Falha da leitura fora do WSL2.
    @llmdoc No WSL2 com a interoperabilidade desligada não há como saber a divisão da memória: quem chama avisa e segue,
            em vez de recusar um modelo que pode caber.
    """
    try:
        return memoria_gpu_gb(), memoria_fisica_gb()
    except RuntimeError:
        if gpu_do_windows():
            return None
        raise


def _selecionar_memoria_amd_registro(entradas: list[dict]) -> int | None:
    """Escolhe `HardwareInformation.qwMemorySize` (em bytes) do adaptador AMD Radeon dentre as subchaves da classe de vídeo.

    @param entradas Lista de dicionários com `ProviderName`, `DriverDesc` e `MemoryBytes`.
    @return int | None Bytes de memória dedicada do adaptador iGPU Radeon correspondente (ou maior `qwMemorySize` AMD).
    @llmdoc Em notebooks híbridos `\0000` pode ser dGPU NVIDIA/Intel ou adaptador virtual: filtra adaptadores AMD
            (`ProviderName` contendo `AMD`/`Advanced Micro` ou `DriverDesc` contendo `Radeon`), prioriza iGPUs RDNA 3.5
            conhecidas (`GPUS_WINDOWS_SUPORTADAS`) e, entre empatados ou genéricos, toma o maior `qwMemorySize`.
    """
    candidatos_amd: list[tuple[bool, int]] = []
    for item in entradas:
        if not isinstance(item, dict):
            continue
        prov = str(item.get("ProviderName") or "")
        desc = str(item.get("DriverDesc") or "")
        match_id = str(item.get("MatchingDeviceId") or "")
        prov_l, desc_l, match_l = prov.lower(), desc.lower(), match_id.lower()
        if not ("amd" in prov_l or "advanced micro" in prov_l or "radeon" in desc_l or "ven_1002" in match_l):
            continue
        mem_raw = item.get("MemoryBytes")
        try:
            mem_bytes = int(mem_raw) if mem_raw is not None else 0
        except (TypeError, ValueError):
            mem_bytes = 0
        if mem_bytes <= 0:
            continue
        eh_igpu_conhecida = alvo_gpu_windows_item(item) is not None
        candidatos_amd.append((eh_igpu_conhecida, mem_bytes))
    if not candidatos_amd:
        return None
    igpus = [mem for conhecida, mem in candidatos_amd if conhecida]
    if igpus:
        return max(igpus)
    return max(mem for _, mem in candidatos_amd)


def _selecionar_cartao_apu_drm_linux(
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> Path | None:
    """Seleciona o diretório `/sys/class/drm/card*/device` da iGPU APU RDNA 3.5 no Linux, ignorando dGPUs discretas.

    @param raiz_drm Raiz `/sys/class/drm`.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes`.
    @return Path | None Diretório `card*/device` da APU integrada, ou None quando indisponível.
    @llmdoc Casa o endereço PCI da APU RDNA 3.5 enumerada no KFD (`110500`/`110501`/`110502`) com `PCI_SLOT_NAME`
            do DRM para nunca somar VRAM/GTT de uma dGPU/eGPU AMD discreta à memória unificada.
    """
    if not raiz_drm.is_dir():
        return None
    from . import energia as modulo_energia
    prefixos_apu = modulo_energia._prefixos_pci_apu_rdna35_kfd(raiz_kfd)
    cartoes_amd: list[tuple[Path, str]] = []
    for dev in sorted(raiz_drm.glob("card*/device")):
        if "-" in dev.parent.name:
            continue
        vendor = dev / "vendor"
        if not vendor.is_file():
            continue
        try:
            if vendor.read_text(encoding="ascii", errors="replace").strip().lower() != "0x1002":
                continue
        except OSError:
            continue
        pci_slot = ""
        uevent = dev / "uevent"
        if uevent.is_file():
            try:
                for linha in uevent.read_text(encoding="ascii", errors="replace").splitlines():
                    if linha.startswith("PCI_SLOT_NAME="):
                        pci_slot = linha.split("=", 1)[1].strip().lower()
                        break
            except OSError:
                pci_slot = ""
        cartoes_amd.append((dev, pci_slot))
    if prefixos_apu:
        for dev, pci_slot in cartoes_amd:
            if any(pci_slot.startswith(pref) for pref in prefixos_apu):
                return dev
        return None
    if len(cartoes_amd) == 1:
        return cartoes_amd[0][0]
    for dev, _ in cartoes_amd:
        boot_vga = dev / "boot_vga"
        try:
            if boot_vga.is_file() and boot_vga.read_text(encoding="ascii", errors="replace").strip() == "1":
                return dev
        except OSError:
            continue
    return None


def _vram_uma_apu_linux_gb(
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> float:
    """Lê em GiB o carveout UMA (`mem_info_vram_total`) exclusivamente da APU integrada no Linux (`0.0` se ausente)."""
    dev = _selecionar_cartao_apu_drm_linux(raiz_drm, raiz_kfd)
    if dev is None:
        return 0.0
    vram = dev / "mem_info_vram_total"
    if not vram.is_file():
        return 0.0
    try:
        val = int(vram.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return 0.0
    return val / 2**30 if val > 0 else 0.0


def memoria_gpu_gb() -> float:
    """Lê a memória dedicada/alocável da GPU (divisão da memória unificada).

    @return float Gigabytes (`HardwareInformation.qwMemorySize` da iGPU AMD no Windows/WSL2; VRAM+GTT da APU no sysfs Linux).
    @throws RuntimeError Se o valor não existir, ou se o Windows não responder ao WSL2.
    @llmdoc No Linux em APUs unificadas soma `mem_info_vram_total` + `mem_info_gtt_total` exclusivamente da iGPU RDNA 3.5
            casada via KFD (ignorando dGPUs discretas). No Windows/WSL2 itera todas as subchaves `0000`, `0001`, ... de
            `CHAVE_CLASSE_VIDEO` filtrando adaptadores AMD/Radeon. A lista de subchaves fica numa variável à parte: sem
            privilégio de administrador, o Windows nega acesso a algumas delas, e o PowerShell sairia com erro.
    """
    if not eh_windows() and not gpu_do_windows():
        dev = _selecionar_cartao_apu_drm_linux()
        if dev is not None:
            vram = dev / "mem_info_vram_total"
            gtt = dev / "mem_info_gtt_total"
            if vram.is_file() or gtt.is_file():
                tot = (int(vram.read_text(encoding="ascii").strip()) if vram.is_file() else 0) + \
                      (int(gtt.read_text(encoding="ascii").strip()) if gtt.is_file() else 0)
                if tot > 0:
                    return tot / 2**30
        return memoria_host_total_gb() * 0.5
    script = (
        f"$chaves = @(Get-ChildItem '{CHAVE_CLASSE_VIDEO}' -ErrorAction SilentlyContinue); "
        "$chaves | Where-Object { $_.PSChildName -match '^\\d{4}$' } "
        "| ForEach-Object { "
        "$p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue; "
        "if ($p) { "
        "$m = $p.'HardwareInformation.qwMemorySize'; "
        "if ($m -is [byte[]] -and $m.Length -ge 8) { $m = [BitConverter]::ToUInt64($m, 0) }; "
        "[PSCustomObject]@{ Key = $_.PSChildName; ProviderName = [string]$p.ProviderName; "
        "DriverDesc = [string]$p.DriverDesc; MatchingDeviceId = [string]$p.MatchingDeviceId; MemoryBytes = $m } "
        "} }"
    )
    dados = powershell_json(script)
    if isinstance(dados, (int, float)) and not isinstance(dados, bool) and dados > 0:
        return float(dados) / 2**30
    mem_bytes = _selecionar_memoria_amd_registro(como_lista(dados))
    if mem_bytes is None:
        raise RuntimeError("GPU dedicated memory not found in the registry")
    return mem_bytes / 2**30


def memoria_fisica_gb() -> float:
    """Lê a RAM física instalada.

    @return float Gigabytes (Win32_PhysicalMemory no Windows e no WSL2; blocos de memória do kernel + carveout UMA VRAM
            no Linux).
    @throws RuntimeError Se a consulta falhar, ou se o Windows não responder ao WSL2.
    @llmdoc Inclui a parte reservada para a GPU: é o total da memória unificada. No Linux bare-metal em APUs AMD
            (Strix Halo), o carveout UMA da BIOS (`mem_info_vram_total`) fica fora dos blocos do kernel, então somar os
            dois recupera a RAM física instalada (ex.: 64 GiB + 64 GiB = 128 GiB). `MemTotal` não serve: já vem sem o
            que o kernel reserva, e a mesma máquina daria 126 GiB.
    """
    if not eh_windows() and not gpu_do_windows():
        blocos = Path("/sys/devices/system/memory")
        try:
            tamanho = int((blocos / "block_size_bytes").read_text(encoding="ascii"), 16)
        except OSError as erro:
            raise RuntimeError(f"cannot read the installed RAM from {blocos}: {erro}") from erro
        ram = len(list(blocos.glob("memory[0-9]*"))) * tamanho / 2**30
        return ram + _vram_uma_apu_linux_gb()
    return sum(int(m["Capacity"]) for m in como_lista(powershell_json(
        "Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity"))) / 2**30


def memoria_alocavel_gpu_gb(gpu: float, fisica: float) -> float:
    """Calcula a memória total realmente alocável pela GPU+NPU no pool unificado (WDDM no Windows, VRAM+GTT no Linux).

    @param gpu Memória dedicada UMA (Windows/WSL2) ou `VRAM + GTT` do sysfs (Linux nativo), em GB.
    @param fisica RAM física total instalada na máquina, em GB.
    @return float Total alocável em GB (pela fórmula exata `dxgmms2.sys` `GraphicsDrivers\\MemoryManager` no Windows/WSL2;
            `min(gpu, max(0.0, fisica - 4.0))` no Linux nativo).
    """
    from . import memoria_unificada

    if os.environ.get(memoria_unificada.VARIAVEL_PERMITIR_MEMORIA_PENDENTE) == "1":
        return memoria_unificada.calcular_orcamento_unificado_alvo_gb(fisica, gpu)
    if not eh_windows() and not gpu_do_windows():
        return min(gpu, max(0.0, fisica - 4.0))
    reg = memoria_unificada.ler_registro_memoria_windows()
    comp_bytes = memoria_unificada.calcular_orcamento_compartilhado_wddm_bytes(
        int(max(0.0, fisica - gpu) * 2**30),
        pct=reg.pct if reg.coleta_ok else None,
        pct_max=reg.pct_max if reg.coleta_ok else None,
        cpu_only_mib=reg.cpu_only_mib if reg.coleta_ok else None,
    )
    return gpu + (comp_bytes / 2**30)


def memoria_cabe(exigencia: dict, gpu: float, fisica: float) -> bool:
    """Diz se a máquina atende a exigência de memória unificada de um modelo.

    @param exigencia Bloco `memory` do modelo no catálogo.
    @param gpu Memória dedicada UMA (Windows/WSL2) ou `VRAM + GTT` total do sysfs (Linux nativo), em GB.
    @param fisica RAM física instalada, em GB.
    @return bool Verdadeiro quando a RAM física e o pool unificado alocável atendem ao modelo.
    """
    if round(fisica) < exigencia["physical_ram_gb"]:
        return False
    alvo = exigencia.get("gpu_allocatable_gb", exigencia["gpu_dedicated_gb"])
    return round(memoria_alocavel_gpu_gb(gpu, fisica)) >= alvo


def alvos_gpu_catalogo_modelo(modelo: dict) -> tuple[str, ...]:
    """Devolve as arquiteturas HIP declaradas em `gpu_targets` do modelo (`('gfx1151',)` quando omitido)."""
    brutos = modelo.get("gpu_targets")
    if isinstance(brutos, list) and brutos and all(isinstance(a, str) and a.strip() for a in brutos):
        return tuple(dict.fromkeys(a.strip() for a in brutos))
    return ("gfx1151",)


def modelo_suporta_gpu_maquina(
    modelo: dict, alvos_maquina: list[str] | None = None
) -> tuple[bool, tuple[str, ...], list[str]]:
    """Verifica se os `gpu_targets` do modelo incluem a arquitetura RDNA 3.5 detectada nesta máquina.

    @param modelo Entrada do catálogo (`models/catalog.json`).
    @param alvos_maquina Lista opcional de alvos/nomes detectados (evita repetir consulta em laços).
    @return tuple[bool, tuple[str, ...], list[str]] `(compativel, alvos_modelo, alvos_detectados)`.
    @llmdoc Quando nenhuma GPU AMD é detectável (ex.: WSL2 `/dev/dxg` sem `/dev/kfd` ou ambiente sem WMI), devolve
            `True` sem falso bloqueio. Quando há GPU AMD detectada fora de RDNA 3.5 (ex.: `gfx1201` no Linux ou
            `AMD Radeon RX 9070 XT` no Windows), devolve `False` com os identificadores detectados.
    """
    alvos_mod = alvos_gpu_catalogo_modelo(modelo)
    if alvos_maquina is None:
        from . import release as modulo_release
        alvos_maquina = modulo_release.detectar_alvos_gpu_maquina()
    alvos_det = [a.strip() for a in alvos_maquina if isinstance(a, str) and a.strip()]
    if not alvos_det:
        return True, alvos_mod, []
    return bool(set(alvos_det) & set(alvos_mod)), alvos_mod, alvos_det


def _ler_rlimit_memlock_bytes() -> int | None:
    """Lê (e eleva automaticamente quando permitido pelo kernel) o limite soft `RLIMIT_MEMLOCK` no Linux/POSIX.

    @return int | None Limite soft efetivo em bytes, ou `None` quando `RLIM_INFINITY` / Windows / WSL2.
    @llmdoc Em Linux bare-metal, o curinga `*` de `/etc/security/limits.d/` não se aplica a `uid 0` (`root`), e sessões
            `sudo`, contêineres sem `CAP_SYS_RESOURCE` ou shells anteriores ao re-login podem iniciar com `soft < hard`.
            Quando `soft` é finito, tenta elevar para `(RLIM_INFINITY, RLIM_INFINITY)` se `geteuid() == 0` e, caso não
            seja permitido, faz fallback para `(hard, hard)` se `hard > soft` antes de reportar o limite efetivo.
    """
    if eh_windows() or gpu_do_windows():
        return None
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY or soft < 0:
            return None
        alvos: list[tuple[int, int]] = []
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            alvos.append((resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        if hard == resource.RLIM_INFINITY or hard > soft:
            cand = (hard, hard)
            if cand not in alvos:
                alvos.append(cand)
        for alvo in alvos:
            try:
                resource.setrlimit(resource.RLIMIT_MEMLOCK, alvo)
                soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                if soft == resource.RLIM_INFINITY or soft < 0:
                    return None
                break
            except (OSError, ValueError):
                continue
        return int(soft)
    except (ImportError, OSError, ValueError):
        return None


def _dica_memlock_linux(aloc_alvo_gb: float = 28.0) -> str:
    """Monta instrução sobre `RLIMIT_MEMLOCK` quando o limite soft de memória fixada é inferior ao orçamento GTT.

    @param aloc_alvo_gb Orçamento alocável alvo em GiB (`28.0` por padrão).
    @return str Instrução em inglês quando `RLIMIT_MEMLOCK` está restrito, ou vazio quando ilimitado/suficiente.
    """
    limite_bytes = _ler_rlimit_memlock_bytes()
    if limite_bytes is None or limite_bytes >= int(aloc_alvo_gb * 2**30):
        return ""
    atual_mb = max(1, int(round(limite_bytes / 2**20)))
    return (
        f"Raise RLIMIT_MEMLOCK (currently {atual_mb} MB < {aloc_alvo_gb:.0f} GB): set 'ulimit -l unlimited' "
        "(or '* soft memlock unlimited' and '* hard memlock unlimited' in /etc/security/limits.conf) so "
        "ROCm GTT / hipHostMalloc page pinning is not blocked."
    )


def _parametros_gtt_linux(_exigencia: dict, fisica: float) -> tuple[int, int]:
    """Calcula `(gttsize_mb, ttm_pages_limit)` em `90%` da RAM visível ao kernel Linux descontando o carveout UMA atual.

    @param _exigencia Bloco `memory` do modelo no catálogo (mantido por compatibilidade de assinatura).
    @param fisica RAM física total instalada em GB (incluindo carveout UMA).
    @return tuple[int, int] `(amdgpu.gttsize em MiB, ttm.pages_limit em páginas de 4 KiB)`.
    """
    from . import memoria_unificada

    vram_uma = _vram_uma_apu_linux_gb()
    ram_visivel_mib = max(8192, int(round(max(0.0, float(fisica) - float(vram_uma)) * 1024.0)))
    gtt_mib = max(8192, (ram_visivel_mib * memoria_unificada.PERCENTUAL_COMMIT_UNIFICADO_ALVO) // 100)
    return gtt_mib, gtt_mib * 256


def _dica_gtt_linux(exigencia: dict, gpu: float, fisica: float) -> str:
    """Monta dica opcional de `amdgpu.gttsize` + `ttm.pages_limit` (e `RLIMIT_MEMLOCK`) para o `doctor` no Linux nativo.

    @param exigencia Bloco `memory` do modelo que cabe.
    @param gpu VRAM + GTT atual em GB.
    @param fisica RAM física total em GB (já somada ao carveout UMA).
    @return str Texto em inglês com a dica `amdgpu.gttsize`/`ttm.pages_limit`/`RLIMIT_MEMLOCK`, ou vazio.
    @llmdoc Desconta `_vram_uma_apu_linux_gb()` de `fisica` para nunca sugerir um `amdgpu.gttsize` maior que a RAM
            visível ao kernel Linux.
    """
    if eh_windows() or gpu_do_windows():
        return ""
    alvo_req = float(exigencia.get("gpu_allocatable_gb", exigencia["gpu_dedicated_gb"]))
    partes: list[str] = []
    if gpu < alvo_req:
        gtt_mb, pages_lim = _parametros_gtt_linux(exigencia, fisica)
        partes.append(
            f"Tip: GPU VRAM+GTT is {gpu:.0f} GB (< {alvo_req:.0f} GB); host-RAM overflow is active, "
            f"or add kernel parameters amdgpu.gttsize={gtt_mb} ttm.pages_limit={pages_lim} to expose larger GTT."
        )
    dica_ml = _dica_memlock_linux(alvo_req)
    if dica_ml:
        partes.append(dica_ml)
    return " ".join(partes)


def _formatar_uma_minima_windows(aloc_min: float, fisica: float) -> str:
    """Formata o resultado da fórmula para o WDDM com limite de 50%, não aplicável ao pool unificado de 90%.

    @param aloc_min Memória GPU alocável mínima exigida pelo modelo (`gpu_allocatable_gb`, ex.: `28`).
    @param fisica RAM física instalada em GB (ex.: `48`).
    @return str Valor formatado em GB (ex.: `'8 GB'` em `48 GB` de RAM, `'0.5 GB'` em `64 GB` de RAM).
    """
    uma_min = max(0.5, 2.0 * float(aloc_min) - float(round(fisica)))
    if abs(uma_min - round(uma_min)) < 1e-6:
        return f"{int(round(uma_min))} GB"
    return f"{uma_min:.1f} GB"


def _correcao_falta_memoria(nome_modelo: str, exigencia: dict, gpu: float, fisica: float) -> str:
    """Monta a instrução específica de SO quando a RAM física ou o pool unificado da máquina não comportam o modelo.

    @param nome_modelo Nome legível do modelo.
    @param exigencia Bloco `memory` do modelo no catálogo.
    @param gpu Memória GPU reportada (`UMA` no Windows; `VRAM + GTT` no Linux), em GB.
    @param fisica RAM física instalada, em GB.
    @return str Texto de correção em inglês para o `doctor`.
    """
    ram_req = exigencia["physical_ram_gb"]
    alvo_req = exigencia.get("gpu_allocatable_gb", exigencia["gpu_dedicated_gb"])
    if round(fisica) < ram_req:
        return f"{nome_modelo} requires at least {ram_req} GB of physical RAM (this machine has {fisica:.0f} GB)."
    linux_nativo = (not eh_windows()) and (not gpu_do_windows())
    if linux_nativo:
        from . import memoria_unificada

        gtt_mb, pages_lim = memoria_unificada.parametros_gtt_unificado_linux(fisica, _vram_uma_apu_linux_gb())
        msg = (
            f"Unified VRAM+GTT pool is {gpu:.1f} GB (< {alvo_req} GB needed by {nome_modelo} on {fisica:.0f} GB RAM): "
            f"run './installer/install.sh --configure-unified-memory' "
            f"(sets amdgpu.gttsize={gtt_mb} and ttm.pages_limit={pages_lim}), "
            "set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB), and reboot."
        )
        dica_ml = _dica_memlock_linux(float(alvo_req))
        return f"{msg} {dica_ml}".strip()
    return (
        r"Run installer\install.ps1 -ConfigureMemoryOnly (imports installer\windows-unified-memory.reg and switches "
        "AMD UMA Carveout to 2 GB; or set BIOS UMA Frame Buffer Size to 2 GB if unsupported), and reboot Windows "
        f"({nome_modelo} needs {alvo_req} GB in the unified host pool on {fisica:.0f} GB RAM)."
    )


def conferir_memoria(modelo_pedido: str | None) -> Resultado:
    """Confere o Modo de Memória Unificado (`100% Host`) e a capacidade da máquina contra os modelos do catálogo.

    @param modelo_pedido Id do modelo escolhido em `--model`, ou None para conferir contra todos.
    @return Resultado Falha se o Modo de Memória Unificado não estiver ativo (sem `NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY=1`)
            ou se o modelo pedido não couber; ok listando o pool unificado ativo e os modelos compatíveis.
    @throws SystemExit Se o modelo pedido não existir no catálogo.
    """
    from . import memoria_unificada

    dica_wsl = ("Set [wsl2] memory=96GB in %USERPROFILE%\\.wslconfig and run 'wsl --shutdown' if you need larger "
                "WSL2 VM buffers.") if gpu_do_windows() else ""
    leituras = ler_memoria()
    if leituras is None:
        return Resultado("Memory", "warn", f"Windows did not report the GPU split to WSL2 (VM RAM "
                         f"{memoria_host_total_gb():.0f} GB)", dica_wsl)
    gpu, fisica = leituras
    permitir_pendente = os.environ.get(memoria_unificada.VARIAVEL_PERMITIR_MEMORIA_PENDENTE) == "1"
    diag_unif = memoria_unificada.avaliar_modo_memoria_unificada(leituras_memoria=leituras)
    if not diag_unif.ativo and not permitir_pendente:
        if modelo_pedido is not None:
            modelo_por_id(modelo_pedido)
        return Resultado("Memory", "fail", diag_unif.motivo_recusa, diag_unif.correcao)

    alocavel = memoria_alocavel_gpu_gb(gpu, fisica)
    uma_exibida = diag_unif.uma_dedicada_gb
    sufixo_pendente = " [reboot pending]" if (not diag_unif.ativo and permitir_pendente) else ""
    leitura = f"Unified Host Mode{sufixo_pendente} (UMA {uma_exibida:.1f} GB, {alocavel:.0f} GB unified pool of {fisica:.0f} GB RAM)"
    if dica_wsl:
        leitura += f" (WSL2 VM RAM {memoria_host_total_gb():.0f} GB)"
    from . import release as modulo_release
    alvos_maq = modulo_release.detectar_alvos_gpu_maquina()
    habilitar_exp = os.environ.get("NAPKIN_ENABLE_EXPERIMENTAL") == "1"
    modelos = [m for m in carregar_catalogo() if habilitar_exp or m.get("status") == "production"]
    if modelo_pedido is not None:
        modelo = modelo_por_id(modelo_pedido)
        ok_gpu, alvos_mod, alvos_gfx = modelo_suporta_gpu_maquina(modelo, alvos_maq)
        if not ok_gpu:
            return Resultado(
                "Memory",
                "fail",
                f"{leitura}; {modelo['name']} targets {', '.join(alvos_mod)} (this machine has {', '.join(alvos_gfx)})",
                "Use a model that supports your GPU target (such as qwen4-35b-a3b).",
            )
        exigencia = modelo["memory"]
        if not memoria_cabe(exigencia, gpu, fisica):
            alvo_req = exigencia.get("gpu_allocatable_gb", exigencia["gpu_dedicated_gb"])
            detalhe_req = f"{alvo_req} GB unified pool on {exigencia['physical_ram_gb']} GB RAM"
            return Resultado(
                "Memory",
                "fail",
                f"{leitura}; {modelo['name']} needs {detalhe_req}",
                _correcao_falta_memoria(modelo["name"], exigencia, gpu, fisica),
            )
        return Resultado("Memory", "ok", f"{leitura}; {modelo['name']} fits", dica_wsl)
    modelos_gpu = [m for m in modelos if modelo_suporta_gpu_maquina(m, alvos_maq)[0]]
    modelos_que_cabem = [m for m in modelos_gpu if memoria_cabe(m["memory"], gpu, fisica)]
    cabem = [m["name"] for m in modelos_que_cabem]
    if not cabem:
        pool_ref = modelos_gpu or modelos
        menor_mod = min(
            pool_ref,
            key=lambda m: (
                m["memory"]["physical_ram_gb"],
                m["memory"].get("gpu_allocatable_gb", m["memory"]["gpu_dedicated_gb"]),
            ),
        )
        return Resultado(
            "Memory",
            "fail",
            f"{leitura}; no model fits",
            _correcao_falta_memoria(menor_mod["name"], menor_mod["memory"], gpu, fisica),
        )
    return Resultado("Memory", "ok", f"{leitura}; fits: {', '.join(cabem)}", dica_wsl)


def _gpu_eh_strix_halo() -> bool:
    """Indica se a GPU detectada nesta máquina é Strix Halo (`gfx1151` / `VEN_1002&DEV_1586` / Radeon `8060S`/`8050S`/`8040S`).

    @return bool Verdadeiro apenas quando Strix Halo é detectada; falso em Strix Point, Krackan Point ou sem leitura.
    @llmdoc Usado por `conferir_energia` para só cobrar o teto de `85 W` do G-Helper em máquinas Strix Halo.
    """
    if not eh_windows():
        if not Path("/dev/kfd").exists():
            return False
        for prop in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties")):
            try:
                txt = prop.read_text(encoding="ascii", errors="replace")
            except OSError:
                continue
            for ln in txt.splitlines():
                if ln.startswith("gfx_target_version ") and ln.split()[1] == "110501":
                    return True
        return False
    try:
        adaptadores = como_lista(
            powershell_json("Get-CimInstance Win32_VideoController | Select-Object Name, PNPDeviceID")
        )
    except Exception:
        return False
    return any(alvo_gpu_windows_item(a or {}) == "gfx1151" for a in adaptadores)


def _extrair_valor_ac_powercfg(saida_powercfg: str, guid_ajuste: str) -> int | None:
    """Extrai o valor AC atual (`0xXXXXXXXX`) de um ajuste `guid_ajuste` na saída de `powercfg /q` (independente de idioma).

    @param saida_powercfg Texto completo devolvido por `powercfg /q SCHEME_CURRENT SUB_PROCESSOR`.
    @param guid_ajuste GUID minúsculo da configuração (`GUID_CPU_MIN_WIN`, `GUID_CPU_MAX_WIN`, `GUID_CPU_FREQ_MAX_WIN`).
    @return int | None Valor inteiro de corrente alternada (AC) atual, ou `None` quando o bloco não estiver presente.
    @llmdoc Cada bloco de configuração em `powercfg /q` traz 5 hexadecimais `0xXXXXXXXX` na ordem fixa
            `(mínimo, máximo, incremento, AC atual, DC atual)` em qualquer idioma do Windows (`en-US`, `pt-BR`, etc.).
    """
    texto_low = saida_powercfg.lower()
    alvo = guid_ajuste.lower()
    pos = texto_low.find(alvo)
    if pos < 0:
        return None
    trecho = saida_powercfg[pos:]
    # Corta no próximo bloco de configuração, se existir, para não capturar valores de outro GUID.
    prox = re.search(r"\n\s*[^\n]*?:\s*[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", trecho[len(alvo):])
    if prox is not None:
        trecho = trecho[: len(alvo) + prox.start()]
    valores_hex = re.findall(r":\s*0x([0-9a-fA-F]{8})\b", trecho)
    if len(valores_hex) < 5:
        return None
    return int(valores_hex[3], 16)


def _ler_limites_cpu_windows() -> tuple[int | None, int | None, int | None]:
    """Lê `(min_pct, max_pct, freq_max_mhz)` em AC do plano ativo do Windows via `powercfg /q`.

    @return tuple[int | None, int | None, int | None] `(PROCTHROTTLEMIN, PROCTHROTTLEMAX, PROCFREQMAX)` ou `(None, None, None)`.
    @llmdoc Consulta somente-leitura; falhas ou saídas simuladas sem os GUIDs retornam `(None, None, None)`.
    """
    try:
        saida = powershell(f"powercfg /q SCHEME_CURRENT {GUID_SUB_PROCESSADOR_WIN}")
    except Exception:
        return None, None, None
    return (
        _extrair_valor_ac_powercfg(saida, GUID_CPU_MIN_WIN),
        _extrair_valor_ac_powercfg(saida, GUID_CPU_MAX_WIN),
        _extrair_valor_ac_powercfg(saida, GUID_CPU_FREQ_MAX_WIN),
    )


def conferir_energia() -> Resultado:
    """Confere o plano de energia (Windows: High performance + CPU min 5% / max 100% + G-Helper; Linux: scaling_governor).

    @return Resultado Aviso fora do perfil de alto desempenho ou quando `PROCTHROTTLEMIN`/`PROCTHROTTLEMAX` desperdiça potência.
    @llmdoc No Linux lê `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` quando disponível. No Windows só
            cobra `85 W` no G-Helper quando a GPU é Strix Halo (`8060S`/`8050S`), e alerta quando `PROCTHROTTLEMIN > 5%`
            (ex.: o padrão `100%/100%` do plano High performance, que prende núcleos ociosos no clock base e rouba
            orçamento do pacote APU da GPU/NPU) ou quando `PROCTHROTTLEMAX < 100%` / `PROCFREQMAX > 0` (que freia o
            despacho HIP/XRT na thread ativa).
    """
    if not eh_windows():
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if not gov.is_file():
            return Resultado("Power", "warn", "cpufreq governor not exposed")
        valor = gov.read_text(encoding="ascii", errors="replace").strip()
        if valor != "performance":
            return Resultado("Power", "warn", f"CPU governor is '{valor}'",
                             "Set CPU governor to 'performance' for peak throughput.")
        return Resultado("Power", "ok", f"CPU governor '{valor}'")
    plano = powershell("powercfg /getactivescheme")
    eh_strix_halo = _gpu_eh_strix_halo()
    avisos = []
    precisa_ajuste_cpu_min_max = False
    if PLANO_ALTO_DESEMPENHO not in plano:
        avisos.append("power plan is not High performance")
    min_cpu, max_cpu, freq_max_mhz = _ler_limites_cpu_windows()
    resumo_cpu = ""
    if min_cpu is not None and max_cpu is not None:
        resumo_cpu = f"CPU min {min_cpu}% / max {max_cpu}%"
        if min_cpu > CPU_MIN_RECOMENDADO_PCT:
            precisa_ajuste_cpu_min_max = True
            avisos.append(
                f"CPU minimum processor state is {min_cpu}% (with max {max_cpu}%, keeps idle cores pinned at base clock "
                f"and steals APU package power from GPU/NPU; recommended: min {CPU_MIN_RECOMENDADO_PCT}%, max {CPU_MAX_RECOMENDADO_PCT}%)"
            )
        if max_cpu < CPU_MAX_RECOMENDADO_PCT or (freq_max_mhz is not None and freq_max_mhz > 0):
            precisa_ajuste_cpu_min_max = True
            extra_mhz = f", cap {freq_max_mhz} MHz" if (freq_max_mhz is not None and freq_max_mhz > 0) else ""
            avisos.append(
                f"CPU maximum processor state is capped at {max_cpu}%{extra_mhz} "
                f"(throttles HIP/XRT host dispatch; recommended: min {CPU_MIN_RECOMENDADO_PCT}%, max {CPU_MAX_RECOMENDADO_PCT}%)"
            )
    config = Path(os.environ.get("APPDATA", "")) / "GHelper" / "config.json"
    if config.exists():
        ajustes = json.loads(config.read_text(encoding="utf-8"))
        modo = ajustes.get("performance_mode")
        total = ajustes.get(f"limit_total_{modo}")
        if eh_strix_halo and total != LIMITE_POTENCIA_W:
            avisos.append(f"G-Helper power limit is {total} W in mode {modo}")
        if ajustes.get(f"auto_boost_{modo}") not in (0, None):
            avisos.append("CPU boost is on")
        detalhe = f"G-Helper mode {modo}, {total} W"
    else:
        detalhe = "power limit not verified (G-Helper not found)"
    if avisos:
        partes_correcao = [
            (
                f"Use the High performance plan, SPL/sPPT/fPPT at {LIMITE_POTENCIA_W} W and CPU boost off."
                if eh_strix_halo
                else "Use the High performance plan and turn CPU boost off for sustained GPU inference."
            )
        ]
        if precisa_ajuste_cpu_min_max:
            partes_correcao.append(
                "Set CPU processor state to min 5% / max 100%: "
                "powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 5 ; "
                "powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100 ; "
                "powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCFREQMAX 0 ; "
                "powercfg /setactive SCHEME_CURRENT"
            )
        return Resultado("Power", "warn", "; ".join(avisos), " ".join(partes_correcao))
    prefixo_plano = f"High performance plan ({resumo_cpu})" if resumo_cpu else "High performance plan"
    return Resultado("Power", "ok", f"{prefixo_plano}, {detalhe}")


def conferir_paginacao() -> Resultado:
    """Confere o tamanho do arquivo de paginação (Windows) ou swap (Linux).

    @return Resultado Aviso abaixo de `PAGINACAO_MINIMA_GB` no Windows; informativo no Linux.
    @llmdoc Windows soma Win32_PageFileUsage; Linux lê `SwapTotal` em `/proc/meminfo`.
    """
    if not eh_windows():
        total = 0.0
        for linha in Path("/proc/meminfo").read_text(encoding="ascii", errors="replace").splitlines():
            if linha.startswith("SwapTotal:"):
                total = int(linha.split()[1]) / (1024 * 1024)
                break
        return Resultado("Swap", "ok", f"{total:.0f} GB")
    arquivos = como_lista(powershell_json("Get-CimInstance Win32_PageFileUsage | Select-Object Name, AllocatedBaseSize"))
    total = sum(int(a["AllocatedBaseSize"]) for a in arquivos) / 1024
    if total < PAGINACAO_MINIMA_GB:
        return Resultado("Page file", "warn", f"{total:.0f} GB",
                         f"Set a page file of at least {PAGINACAO_MINIMA_GB} GB so loading the weights never fails.")
    return Resultado("Page file", "ok", f"{total:.0f} GB")


def carregar_catalogo() -> list[dict]:
    """Lê os modelos do catálogo.

    @return list[dict] Modelos na ordem do arquivo.
    @throws ValueError Se o catálogo não tiver a lista `modelos`.
    @llmdoc O catálogo fica em `models/catalog.json`.
    """
    dados = json.loads(CATALOGO.read_text(encoding="utf-8"))
    if not isinstance(dados.get("modelos"), list):
        raise ValueError(f"{CATALOGO}: missing 'modelos' list")
    return dados["modelos"]


def conferir_disco(pasta: Path) -> Resultado:
    """Confere o disco livre na unidade dos pesos contra o menor `disk_gb` entre os modelos que cabem na memória.

    @param pasta Raiz dos pesos.
    @return Resultado Aviso quando não cabe o menor modelo compatível com a memória da máquina ainda não baixado.
    @llmdoc Em máquinas de 48/64 GB, considera Glimmer e Qwen4 conforme o catálogo e a memória alocável. Se algum
            dos modelos compatíveis já estiver baixado em `<pasta>/<id>` (`pesos_prontos`), o disco conta como ok.
    """
    alvo = pasta
    while not alvo.exists() and alvo.parent != alvo:
        alvo = alvo.parent
    livre = shutil.disk_usage(alvo).free / 2**30
    rotulo_unidade = Path(alvo).anchor if eh_windows() else str(alvo)
    modelos_producao = [m for m in carregar_catalogo() if m["status"] == "production"]
    try:
        leituras = ler_memoria()
    except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError):
        leituras = None
    if leituras is not None:
        candidatos = [m for m in modelos_producao if memoria_cabe(m["memory"], *leituras)]
    else:
        candidatos = list(modelos_producao)
    if not candidatos and modelos_producao:
        candidatos = [min(modelos_producao, key=lambda m: m["disk_gb"])]
    ja_baixado = next((m for m in candidatos if pesos_prontos(pasta / m["id"], m)), None)
    if ja_baixado is not None:
        return Resultado("Disk", "ok", f"{livre:.0f} GB free on {rotulo_unidade} ({ja_baixado['name']} already "
                         "downloaded)")
    menor = min(candidatos, key=lambda m: m["disk_gb"], default=None)
    if menor is not None and livre < menor["disk_gb"]:
        return Resultado("Disk", "warn", f"{livre:.0f} GB free on {rotulo_unidade}",
                         f"{menor['name']} needs about {menor['disk_gb']} GB of disk.")
    return Resultado("Disk", "ok", f"{livre:.0f} GB free on {rotulo_unidade}")


def conferir_python_rocm() -> Resultado:
    """Confere Python e o ROCm (`$ROCM_PATH`, `.venv` ou pasta compartilhada; no Linux, também `/opt/rocm`).

    @return Resultado Falha sem ROCm (ou com o 10.2 no WSL2, que trava); aviso quando fora do `.venv` no Windows, com
            versão diferente da testada ou com um motor baixado cujo ROCm falta.
    @llmdoc No Linux aceita Python >= 3.12 e avalia o ROCm de execução por `requisitos_linux.situacao_rocm`; o compilador
            é conferido em `conferir_ferramentas_build`, porque os binários publicados não precisam dele.
    """
    if not eh_windows():
        if sys.version_info < (3, 12):
            return Resultado("Python/ROCm", "fail", f"Python {sys.version.split()[0]}", "Run NAPKIN with Python 3.12+.")
        from .requisitos_linux import situacao_rocm
        estado, mensagem, correcao = situacao_rocm()
        return Resultado("Python/ROCm", estado, f"Python {sys.version.split()[0]}, {mensagem}", correcao)
    from . import rocm
    if sys.version_info[:2] != (3, 12):
        return Resultado("Python/ROCm", "fail", f"Python {sys.version.split()[0]}", "Run NAPKIN with Python 3.12.")
    ambiente = RAIZ / ".venv"
    if not ambiente.is_dir() or Path(sys.prefix).resolve() != ambiente.resolve():
        return Resultado("Python/ROCm", "warn", f"Python {sys.version.split()[0]}, NAPKIN not installed yet",
                         rf"Install it from PowerShell with: {RAIZ}\installer\install.ps1")
    instalacao = rocm.para_rodar_windows()
    if instalacao is None:
        return Resultado("Python/ROCm", "fail", "ROCm not installed", r"Run installer\install.ps1.")
    descricao = f"Python {sys.version.split()[0]}, {instalacao.descricao()}"
    sem_rocm = [exe.parent.name for exe in sorted(PASTA_KERNELS_PADRAO.glob(f"*/{NOME_EXECUTAVEL_RESIDENTE}"))
                if rocm.para_rodar_windows(exe) is None]
    if sem_rocm:
        return Resultado("Python/ROCm", "warn", descricao, "The engine of these models was compiled with another ROCm; "
                         "install it with: " + ", ".join(f"napkin pull {m}" for m in sem_rocm))
    if not instalacao.da_serie_padrao():
        return Resultado("Python/ROCm", "warn", descricao, rf"Tested with ROCm {rocm.SERIE}: run installer\install.ps1 and, if "
                         f"{rocm.VARIAVEL_ROCM} points to another version, unset it.")
    return Resultado("Python/ROCm", "ok", descricao)


def conferir_ferramentas_build() -> Resultado:
    """Confere as ferramentas do `napkin build` (MSVC, Windows SDK e SDK do XRT; no Linux, o ROCm).

    @return Resultado Aviso com o que falta e como instalar; ok com as pastas achadas.
    @llmdoc Só quem compila o motor precisa delas, por isso nunca é falha. O que falta do ROCm para compilar não é aviso:
            o próprio build pede e instala.
    """
    from . import build as modulo_build
    faltas = modulo_build.faltas_ferramentas()
    if faltas:
        return Resultado("Build tools", "warn", "missing (only needed for 'napkin build')", "; ".join(faltas))
    if not eh_windows():
        rocm = modulo_build.localizar_rocm_linux(permitir_extrair=False)
        if rocm is None and modulo_build.tem_wheel_rocm_sdk():
            return Resultado("Build tools", "ok", "ROCm SDK wheel (unpacked on first 'napkin build')")
        if rocm is None:
            return Resultado("Build tools", "ok", "ROCm not installed ('napkin build' offers to install it)")
        return Resultado("Build tools", "ok", f"ROCm Linux {rocm}")
    return Resultado("Build tools", "ok", f"MSVC {modulo_build.localizar_msvc()}, Windows SDK "
                     f"{modulo_build.localizar_windows_sdk()}, XRT {modulo_build.localizar_xrt()}")


def config(argumentos: argparse.Namespace) -> int:
    """Mostra, define ou redefine a configuração local em `dados/config.json` (ex.: `weights_dir`).

    @param argumentos Opções (`--weights-dir`, `--reset`); sem nenhuma, mostra a pasta em vigor e a origem dela.
    @return int 0.
    @throws SystemExit `--weights-dir` junto com `--reset`.
    @llmdoc `dados/config.json` fica sob `/dados/` (fora do Git) e nunca é sobrescrito por `git pull`. A variável de
            ambiente `NAPKIN_WEIGHTS_DIR`, quando definida, sobrescreve `dados/config.json` para a sessão atual.
    """
    if argumentos.weights_dir is not None and argumentos.reset:
        raise SystemExit("use only one of --weights-dir and --reset at a time")
    if argumentos.reset:
        dados = ler_config_local()
        dados.pop("weights_dir", None)
        salvar_config_local(dados)
        print(f"Reset weights_dir to default ({PASTA_PESOS_PADRAO})", flush=True)
        return 0
    if argumentos.weights_dir is not None:
        bruto = argumentos.weights_dir.strip()
        eh_drive_win = (len(bruto) >= 3 and bruto[0].isalpha() and bruto[1] == ":" and bruto[2] in ("\\", "/"))
        if eh_drive_win and not eh_windows():
            traduzido = _normalizar_caminho_pesos(bruto, "--weights-dir")
            valor_salvo = bruto.replace("/", "\\")
        else:
            destino = Path(bruto).expanduser()
            if not destino.is_absolute():
                destino = destino.resolve()
            traduzido = _normalizar_caminho_pesos(str(destino), "--weights-dir")
            valor_salvo = str(traduzido)
        dados = ler_config_local()
        dados["weights_dir"] = valor_salvo
        salvar_config_local(dados)
        if eh_drive_win and not eh_windows():
            print(f"Saved weights_dir = {valor_salvo} (WSL2 path: {traduzido}) in {CAMINHO_CONFIG_LOCAL}", flush=True)
        else:
            print(f"Saved weights_dir = {valor_salvo} in {CAMINHO_CONFIG_LOCAL}", flush=True)
        if os.environ.get(VARIAVEL_PESOS_DIR, "").strip():
            print(f"Note: {VARIAVEL_PESOS_DIR} is set in this shell and takes precedence over {CAMINHO_CONFIG_LOCAL}",
                  flush=True)
        return 0
    raiz, origem = resolver_pasta_pesos_raiz()
    print(f"weights_dir: {raiz} (source: {origem})", flush=True)
    return 0


def _conferir_disco_configurado(weights_root: Path | None) -> Resultado:
    """Resolve `weights_root` (ou `pasta_pesos_raiz()`) e executa `conferir_disco` sem derrubar `doctor`.

    @param weights_root Pasta de `--weights-root`, ou None para consultar `pasta_pesos_raiz()`.
    @return Resultado Resultado da conferência de disco ou falha descritiva de `dados/config.json`.
    """
    try:
        raiz_pesos = weights_root if weights_root is not None else pasta_pesos_raiz()
    except SystemExit as erro:
        return Resultado("Disk", "fail", f"invalid weights_dir configuration: {erro}",
                         "Fix or reset dados/config.json with 'napkin config --reset'.")
    return conferir_disco(raiz_pesos)


def executar_conferencias_doctor(weights_root: Path | None, modelo_pedido: str | None) -> list[Resultado]:
    """Roda todas as conferências de prontidão da máquina do `napkin doctor` sem imprimir saída.

    @param weights_root Pasta de `--weights-root`, ou None para consultar `pasta_pesos_raiz()`.
    @param modelo_pedido Identificador opcional de `--model`, ou None para conferir todos os modelos do catálogo.
    @return list[Resultado] Resultados na ordem determinística de avaliação.
    @llmdoc Usa pares explícitos `(nome_canonico, funcao)` para que qualquer exceção produza `Resultado(nome_canonico, "fail", ...)`
            com o mesmo rótulo canônico consumido por `montar_relatorio_doctor_json`, sem interromper as demais.
    """
    conferencias: list[tuple[str, Callable[[], Resultado]]] = [
        ("Windows" if eh_windows() else "OS", conferir_windows),
        ("GPU", conferir_gpu),
        ("NPU", conferir_npu),
        ("Memory", lambda: conferir_memoria(modelo_pedido)),
        ("Power", conferir_energia),
        ("Page file" if eh_windows() else "Swap", conferir_paginacao),
        ("Disk", lambda: _conferir_disco_configurado(weights_root)),
        ("Python/ROCm", conferir_python_rocm),
        ("Build tools", conferir_ferramentas_build),
    ]
    resultados: list[Resultado] = []
    for nome_canonico, conferencia in conferencias:
        try:
            resultados.append(conferencia())
        except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError) as erro:
            resultados.append(Resultado(nome_canonico, "fail", f"could not check: {erro}"))
    return resultados


def doctor(argumentos: argparse.Namespace) -> int:
    """Roda todas as conferências e imprime o resultado em texto humano ou JSON estruturado (`--json`).

    @param argumentos Opções da linha de comando (`--weights-root`, `--model` e `--json`).
    @return int 0 sem falha; 1 com alguma falha.
    @llmdoc Sem `--model`, a memória é conferida contra todos os modelos do catálogo. Sem `--weights-root`,
            usa `pasta_pesos_raiz()` (`NAPKIN_WEIGHTS_DIR` > `dados/config.json` > `weights/`), com erro de
            `dados/config.json` reportado na conferência de disco sem abortar as demais. Com `--json`, emite o objeto
            determinístico em `en-US` consumido pelo `BackendManager` do Lemonade.
    """
    weights_root = getattr(argumentos, "weights_root", None)
    modelo_pedido = getattr(argumentos, "model", None)
    resultados = executar_conferencias_doctor(weights_root, modelo_pedido)
    if getattr(argumentos, "json", False):
        from . import lemonade as modulo_lemonade

        relatorio = modulo_lemonade.montar_relatorio_doctor_json(resultados, weights_root=weights_root)
        print(json.dumps(relatorio, indent=2), flush=True)
        return 0 if relatorio["ok"] else 1
    marcas = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
    for r in resultados:
        print(f"[{marcas[r.estado]}] {r.nome}: {r.mensagem}")
        if r.correcao:
            print(f"       -> {r.correcao}")
    return 1 if any(r.estado == "fail" for r in resultados) else 0


def pull(argumentos: argparse.Namespace) -> int:
    """Propõe e baixa um ou mais modelos do catálogo.

    @param argumentos Opções (`model` opcional: id ou `TODOS_MODELOS`; `--weights-root`, `--yes`, `--recommend-only`).
    @return int 0 com os downloads feitos e conferidos, com a escolha cancelada ou, com `--recommend-only`, com a
            recomendação impressa. 1 quando só a troca do MTP falhou: o resto foi feito, e o motivo sai no fim.
    @throws SystemExit Modelo desconhecido, nenhum modelo que caiba, modelo pedido que não cabe, disco
            insuficiente para os escolhidos, escolha inválida no menu, e os erros de `baixar_modelo`.
    @llmdoc Cruza a exigência de memória de cada modelo (divisão da GPU e RAM física) e o disco da pasta de pesos com a
            máquina. O recomendado é o maior modelo que cabe (maior exigência de GPU, depois de RAM). Sem `model`,
            mostra o menu de `escolher_modelos` (com `--yes`, baixa o recomendado sem perguntar); com um id, baixa esse
            modelo pedindo [y/N]; com `all`, baixa os que cabem. O disco livre é conferido uma vez contra a soma dos escolhidos cuja pasta ainda não existe (pasta existente = retomada). Modelo já
            baixado e completo (`pesos_prontos`) conta como "downloaded": cabe sem exigir disco e não é baixado de novo.
            Se o catálogo pede um MTP mais novo que o da pasta (`converter.mtp`), só o MTP é baixado, e no lugar.
            Imprime o `api_id` de cada um, o id do modelo nas respostas do servidor HTTP. Com o id de uma variante importada,
            instala ou atualiza só o motor dela. Aceita também o nome do modelo no Lemonade e o repositório do Hugging Face.
    """
    if argumentos.model and argumentos.model != TODOS_MODELOS:
        from . import lemonade as modulo_lemonade
        argumentos.model = modulo_lemonade.traduzir_identificador_lemonade(argumentos.model) or argumentos.model
    if argumentos.model and argumentos.model != TODOS_MODELOS and not argumentos.recommend_only:
        pedido = modelo_por_id(argumentos.model)
        if pedido.get("base"):
            print(f"{pedido['id']} was added with 'napkin import': only its engine, the one of {pedido['base']}, is updated")
            instalar_motor(pedido["base"])
            return 0
    habilitar_exp_pull = os.environ.get("NAPKIN_ENABLE_EXPERIMENTAL") == "1"
    modelos = [m for m in carregar_catalogo() if habilitar_exp_pull or m.get("status") == "production"]
    leituras = ler_memoria()
    raiz = argumentos.weights_root if argumentos.weights_root is not None else pasta_pesos_raiz()
    raiz.mkdir(parents=True, exist_ok=True)
    livre = shutil.disk_usage(raiz).free / 2**30
    memoria = (f"GPU memory: {leituras[0]:.0f} GB, RAM: {leituras[1]:.0f} GB" if leituras else
               "GPU memory: unknown (Windows did not answer WSL2; the memory requirement was not checked)")
    print(f"Weights root: {raiz}\n{memoria}, free disk: {livre:.0f} GB\n")
    from . import release as modulo_release
    alvos_maq_pull = modulo_release.detectar_alvos_gpu_maquina()
    cabem = []
    texto_baixados = {m["id"] for m in modelos if pesos_prontos(raiz / m["id"], m)}
    visao_pendentes = {m["id"] for m in modelos
                       if m["id"] in texto_baixados and _visao_pendente_no_pull(raiz / m["id"], m)}
    dflash2_pendentes = {m["id"] for m in modelos
                         if m["id"] in texto_baixados and _dflash2_pendente_no_pull(raiz / m["id"], m)}
    mtp_pendentes = {m["id"] for m in modelos
                     if m["id"] in texto_baixados and _mtp_pendente_no_pull(raiz / m["id"], m)}
    modelos_por_id = {m["id"]: m for m in modelos}
    shared_brutos = {m["id"] for m in modelos
                     if m["id"] in texto_baixados and _shared_expert_pendente_no_pull(raiz / m["id"], m)}
    disco_shared_por_id = {mid: _disco_shared_pendente_gb(raiz / mid, modelos_por_id[mid]) for mid in shared_brutos}
    shared_adiados: dict[str, int] = {}
    for mid in shared_brutos:
        m_sh_ref = modelos_por_id[mid]
        custo_sh = disco_shared_por_id[mid]
        exige_com_shared = (
            max(_disco_visao_modelo_gb(m_sh_ref), _tamanho_visao_modelo_gb(m_sh_ref) + custo_sh)
            if mid in visao_pendentes
            else custo_sh
        )
        exige_sem_shared = _disco_visao_modelo_gb(m_sh_ref) if mid in visao_pendentes else 0
        if exige_sem_shared <= livre < exige_com_shared:
            shared_adiados[mid] = int(math.ceil(exige_com_shared))
    shared_pendentes = shared_brutos - set(shared_adiados)
    baixados = texto_baixados - visao_pendentes - dflash2_pendentes - mtp_pendentes - shared_pendentes

    for m in modelos:
        ok_gpu_m, alvos_mod_m, _ = modelo_suporta_gpu_maquina(m, alvos_maq_pull)
        exigencia = m["memory"]
        baixado = m["id"] in baixados
        so_visao = m["id"] in visao_pendentes
        com_df2 = m["id"] in dflash2_pendentes
        com_mtp = m["id"] in mtp_pendentes
        com_shared = m["id"] in shared_pendentes
        custo_sh_m = disco_shared_por_id.get(m["id"], DISCO_SHARED_BF16_GB)
        gb_adiado = shared_adiados.get(m["id"])
        custo_vis_m = _disco_visao_modelo_gb(m)
        tam_vis_m = _tamanho_visao_modelo_gb(m)
        ja_df2_m = _bytes_ja_gravados_pasta_gb(raiz / m["id"] / "dflash2") if com_df2 else 0.0
        custo_df2_m = max(2, int(math.ceil(_disco_dflash2_modelo_gb(m) - ja_df2_m))) if com_df2 else 0
        disco_modelo_m = int(m["disk_gb"])
        ja_modelo_m = _bytes_ja_gravados_pasta_gb(raiz / m["id"])
        disco_restante_modelo_m = max(2, int(math.ceil(disco_modelo_m - ja_modelo_m))) if ja_modelo_m > 0.0 else disco_modelo_m
        if so_visao and com_shared:
            disco_preciso = max(custo_vis_m, tam_vis_m + custo_sh_m) + custo_df2_m
        elif so_visao:
            disco_preciso = custo_vis_m + custo_df2_m
        elif com_shared:
            disco_preciso = custo_sh_m + custo_df2_m
        elif com_df2:
            disco_preciso = custo_df2_m
        else:
            disco_preciso = 0 if baixado or com_mtp else disco_restante_modelo_m
        if not ok_gpu_m:
            situacao = f"unsupported GPU (needs {', '.join(alvos_mod_m)})"
        elif (leituras is None or memoria_cabe(exigencia, *leituras)) and livre >= disco_preciso:
            pendencias = []
            if so_visao:
                pendencias.append("vision missing")
            if com_df2:
                pendencias.append("DFlash2 drafter missing")
            if com_shared:
                pendencias.append("shared_expert BF16 update available")
            elif gb_adiado is not None:
                pendencias.append(f"shared_expert BF16 update deferred: needs {gb_adiado} GB free")
            if com_mtp:
                pendencias.append("MTP update available")
            if pendencias:
                prefixo_sit = "fits" if (so_visao or com_df2) else "downloaded"
                situacao = f"{prefixo_sit} ({', '.join(pendencias)})"
            else:
                situacao = "downloaded" if baixado else "fits"
            cabem.append(m)
        else:
            situacao = "does not fit"
        print(f"  {m['id']:<20} {m['name']:<38} {m['status']:<13} {disco_modelo_m:>4} GB  {situacao}")
    cabem.sort(
        key=lambda m: (
            m["memory"].get("gpu_allocatable_gb", m["memory"]["gpu_dedicated_gb"]),
            m["memory"]["physical_ram_gb"],
        ),
        reverse=True,
    )
    perguntar = not argumentos.yes
    if argumentos.model and argumentos.model != TODOS_MODELOS:
        escolhido = modelo_do_catalogo(argumentos.model)
        if not habilitar_exp_pull and escolhido.get("status") != "production":
            raise SystemExit(f"{escolhido['id']} is not enabled in this release")
        ok_gpu_esc, alvos_mod_esc, alvos_gfx_esc = modelo_suporta_gpu_maquina(escolhido, alvos_maq_pull)
        if not ok_gpu_esc:
            raise SystemExit(
                f"{escolhido['id']} requires GPU target(s) {', '.join(alvos_mod_esc)}, "
                f"while this machine has {', '.join(alvos_gfx_esc)}"
            )
        if all(m["id"] != escolhido["id"] for m in cabem):
            raise SystemExit(f"{escolhido['id']} does not fit this machine; run 'napkin doctor --model {escolhido['id']}'")
        escolhidos = [escolhido]
    elif not cabem:
        raise SystemExit("no model fits this machine; run 'napkin doctor'")
    elif argumentos.model == TODOS_MODELOS:
        escolhidos = list(cabem)
    else:
        recomendado = cabem[0]
        print(f"\nRecommended: {recomendado['id']}")
        print(f"API model id when served: {recomendado['api_id']}")
        if argumentos.recommend_only:
            return 0
        if argumentos.yes:
            escolhidos = [recomendado]
        else:
            escolhidos = escolher_modelos(
                cabem, baixados, visao_pendentes, mtp_pendentes, shared_pendentes, dflash2_pendentes,
            )
            perguntar = False
    if argumentos.recommend_only:
        for m in escolhidos:
            print(f"API model id when served: {m['api_id']}")
        return 0
    if not escolhidos:
        return 0
    for m in escolhidos:
        if m["id"] in baixados:
            print(f"\n{m['id']} is already downloaded in {raiz / m['id']}")
    todos_escolhidos = list(escolhidos)
    escolhidos = [m for m in escolhidos if m["id"] not in baixados]
    novos = [m for m in escolhidos if not (raiz / m["id"]).is_dir()]
    apenas_visao = [m for m in escolhidos if m["id"] in visao_pendentes]
    apenas_df2 = [m for m in escolhidos if m["id"] in dflash2_pendentes and m not in novos]
    apenas_shared = [m for m in escolhidos if m["id"] in shared_pendentes and m not in novos]
    soma_tam_visao = sum(_tamanho_visao_modelo_gb(m) for m in apenas_visao)
    folga_pico_visao = max((_disco_visao_modelo_gb(m) - _tamanho_visao_modelo_gb(m) for m in apenas_visao), default=0.0)
    disco_visao_pico = int(math.ceil(soma_tam_visao + folga_pico_visao)) if apenas_visao else 0
    soma_tam_df2 = sum(
        max(0.5, _tamanho_dflash2_modelo_gb(m) - _bytes_ja_gravados_pasta_gb(raiz / m["id"] / "dflash2"))
        for m in apenas_df2
    )
    folga_pico_df2 = max((_disco_dflash2_modelo_gb(m) - _tamanho_dflash2_modelo_gb(m) for m in apenas_df2), default=0.0)
    disco_df2_total = int(math.ceil(soma_tam_df2 + folga_pico_df2)) if apenas_df2 else 0
    disco_novos = sum(int(m["disk_gb"]) for m in novos)
    disco_obrigatorio = disco_novos + disco_visao_pico + disco_df2_total
    maior_custo_shared = max((disco_shared_por_id.get(m["id"], DISCO_SHARED_BF16_GB) for m in apenas_shared), default=0)
    disco_shared_apos_visao = int(math.ceil(soma_tam_visao + maior_custo_shared)) if maior_custo_shared > 0 else 0
    disco_total = disco_novos + max(disco_visao_pico, disco_shared_apos_visao) + disco_df2_total
    if apenas_shared and disco_obrigatorio <= livre < disco_total:
        adiar_lote = [m for m in apenas_shared if disco_shared_por_id.get(m["id"], DISCO_SHARED_BF16_GB) > 0]
        ids_adiados_lote = ", ".join(m["id"] for m in adiar_lote)
        print(
            f"\nDeferring optional shared_expert BF16 upgrade for {ids_adiados_lote} "
            f"(needs about {disco_total} GB free together with selected downloads, found {livre:.1f} GB on {raiz}).",
            flush=True,
        )
        for m_sh in adiar_lote:
            shared_adiados[m_sh["id"]] = disco_total
        somente_shared_ids = {
            m_sh["id"] for m_sh in adiar_lote
            if m_sh["id"] not in visao_pendentes
            and m_sh["id"] not in dflash2_pendentes
            and m_sh["id"] not in mtp_pendentes
        }
        apenas_shared = [m for m in apenas_shared if m not in adiar_lote]
        escolhidos = [m for m in escolhidos if m["id"] not in somente_shared_ids]
        disco_total = disco_obrigatorio
    if disco_total > livre:
        nomes_disco = ", ".join(dict.fromkeys(m["id"] for m in novos + apenas_visao + apenas_df2 + apenas_shared))
        raise SystemExit(f"{nomes_disco} need about {disco_total} GB free disk, found {livre:.1f} GB on {raiz}")
    if escolhidos:
        avisar_hf_token()
    falhas_mtp: list[str] = []
    erros_download: list[str] = []
    for escolhido in escolhidos:
        try:
            falha = baixar_modelo(
                escolhido,
                raiz,
                perguntar,
                pular_shared=escolhido["id"] in shared_adiados,
            )
            if falha:
                falhas_mtp.append(falha)
        except SystemExit as erro_mod:
            if len(todos_escolhidos) <= 1:
                raise
            msg_erro = str(erro_mod) or f"{escolhido['id']} download failed"
            print(f"\nError while pulling {escolhido['id']}: {msg_erro}", file=sys.stderr, flush=True)
            erros_download.append(f"{escolhido['id']}: {msg_erro}")
    from . import release
    motores_prontos: list[str] = []
    for m in todos_escolhidos:
        if pesos_prontos(raiz / m["id"], m):
            print()
            release.garantir_pacote(m["id"], PASTA_KERNELS_PADRAO / m["id"], raiz / m["id"],
                                    PASTA_DADOS_DOWNLOADS / m["id"])
            motores_prontos.append(m["id"])
    if motores_prontos:
        preparar_rocm(motores_prontos)
    for falha in falhas_mtp:
        print(f"\n{falha}", flush=True)
    if erros_download:
        raise SystemExit("; ".join(erros_download))
    return 1 if falhas_mtp else 0


def preparar_rocm(motores: list[str]) -> None:
    """Confere o ROCm no Linux ou garante, no Windows, o que os motores instalados usam.

    @param motores Ids do catálogo com o motor instalado.
    @return None
    """
    if not eh_windows():
        from .requisitos_linux import situacao_rocm
        estado, mensagem, correcao = situacao_rocm()
        if estado != "ok":
            print(f"\nBefore loading the model: {mensagem}. {correcao}", flush=True)
        return
    from .rocm import garantir_para_motor
    for motor_id in motores:
        garantir_para_motor(PASTA_KERNELS_PADRAO / motor_id / NOME_EXECUTAVEL_RESIDENTE)


def instalar_motor(motor_id: str) -> None:
    """Instala ou atualiza só o motor de um modelo do catálogo, sem os pesos nem a torre de visão dele.

    @param motor_id Id do catálogo.
    @return None
    @throws SystemExit Os de `release.garantir_pacote`.
    """
    from . import release
    release.garantir_pacote(motor_id, PASTA_KERNELS_PADRAO / motor_id, pasta_pesos_raiz() / motor_id,
                            PASTA_DADOS_DOWNLOADS / motor_id, com_visao=False)
    preparar_rocm([motor_id])


def avisar_hf_token() -> None:
    """Avisa quando o download vai sem token do Hugging Face e diz como configurar.

    @return None
    @llmdoc O Hugging Face limita a vazão de downloads anônimos. O `huggingface_hub` e o conversor do Qwen4 leem
            `HF_TOKEN` (ou `HUGGING_FACE_HUB_TOKEN`) do ambiente; sem nenhuma das duas, imprime o passo a passo do
            sistema (PowerShell ou shell do Linux). Não é erro: o download segue anônimo.
    """
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    passos = ('  $env:HF_TOKEN = "hf_..."          # this PowerShell window only\n'
              '  setx HF_TOKEN "hf_..."            # permanent (open a new terminal afterwards)') if eh_windows() else (
              '  export HF_TOKEN="hf_..."          # this shell only (add it to ~/.bashrc to keep it)')
    print("\nTip: no Hugging Face token found, so downloads are rate-limited. For faster downloads, create a free "
          f"read token at https://huggingface.co/settings/tokens and set it before the download:\n{passos}", flush=True)


def escolher_modelos(cabem: list[dict], baixados: set[str], visao_pendentes: set[str],
                     mtp_pendentes: set[str], shared_pendentes: set[str] | frozenset[str] = frozenset(),
                     dflash2_pendentes: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """Pergunta à pessoa quais modelos baixar.

    @param cabem Modelos que cabem, do maior para o menor; o primeiro é o recomendado.
    @param baixados Ids dos modelos já baixados e completos.
    @param visao_pendentes Ids cujo texto já está completo e falta apenas a torre de visão.
    @param mtp_pendentes Ids cujo texto já está completo e há um MTP mais novo para baixar.
    @param shared_pendentes Ids cujo texto já está completo em `v1` e têm atualização BF16 do `shared_expert` (`v2`).
    @param dflash2_pendentes Ids cujo texto já está completo e falta apenas o proponente `DFlash2` (`dflash2/`).
    @return list[dict] Modelos escolhidos, na ordem do menu; lista vazia quando a pessoa cancela.
    @throws SystemExit Se a resposta não for uma das opções do menu.
    @llmdoc Enter escolhe o recomendado; um número escolhe aquele modelo; `a` escolhe todos os do menu; `q` cancela.
            Modelo já baixado aparece marcado e não soma no total de `a`.
    """
    def tamanho(m: dict) -> float:
        """GB que faltam baixar do modelo, ou o tamanho dele quando já está completo."""
        if m["id"] not in (visao_pendentes | mtp_pendentes | set(shared_pendentes) | set(dflash2_pendentes)):
            return m["disk_gb"]
        return round(
            (_tamanho_visao_modelo_gb(m) if m["id"] in visao_pendentes else 0)
            + (_tamanho_dflash2_modelo_gb(m) if m["id"] in dflash2_pendentes else 0)
            + (TAMANHO_SHARED_BF16_GB if m["id"] in shared_pendentes else 0)
            + (m["converter"]["mtp"]["size_gb"] if m["id"] in mtp_pendentes else 0),
            2,
        )

    print("\nWhich model do you want to download?")
    for numero, m in enumerate(cabem, start=1):
        notas = [n for n, sim in (("recommended", numero == 1), ("already downloaded", m["id"] in baixados),
                                  ("vision tower missing", m["id"] in visao_pendentes),
                                  ("DFlash2 drafter missing", m["id"] in dflash2_pendentes),
                                  ("shared_expert BF16 update", m["id"] in shared_pendentes),
                                  ("MTP update", m["id"] in mtp_pendentes)) if sim]
        print(f"  {numero}) {m['id']}  {tamanho(m)} GB{' (' + ', '.join(notas) + ')' if notas else ''}")
    total_gb = sum(tamanho(m) for m in cabem if m["id"] not in baixados)
    print(f"  a) all of the above  {total_gb:g} GB to download")
    print("  q) cancel")
    resposta = input("Choice [1]: ").strip().lower()
    if resposta == "q":
        return []
    if resposta == "a":
        return list(cabem)
    if resposta == "":
        return [cabem[0]]
    if resposta.isdigit() and 1 <= int(resposta) <= len(cabem):
        return [cabem[int(resposta) - 1]]
    raise SystemExit(f"invalid choice {resposta!r}: answer a number from 1 to {len(cabem)}, 'a' or 'q'")


def baixar_modelo(escolhido: dict, raiz: Path, perguntar: bool, *, pular_shared: bool = False) -> str | None:
    """Baixa (e converte, quando o catálogo pede) um modelo para `<raiz>/<id>` e confere a pasta.

    @param escolhido Entrada do catálogo.
    @param raiz Raiz dos pesos.
    @param perguntar Verdadeiro para pedir confirmação [y/N] antes de baixar.
    @param pular_shared Verdadeiro quando `pull` adiou a migração opcional `shared_expert` por falta de 4 GB livres.
    @return str | None Mensagem da troca do MTP que falhou, ou None. Não é erro fatal: o motor funciona com o MTP anterior.
    @throws SystemExit Conversor desconhecido, falha de conversão/download, migração do `shared_expert` com o residente do
            modelo vivo ou pasta baixada que não passa em `conferir_pesos` (ou torre de visão inválida quando exigida pelo
            molde).
    @llmdoc Modelos já no formato do motor usam `huggingface_hub.snapshot_download` (incluindo `dflash2/` oficial quando
            `model_type == "muse_glimmer"`); modelos com bloco `converter`
            usam `conversor_qwen4.py` (só NumPy), com retomada por shard e extração streaming da torre de visão em
            `<raiz>/<id>/vision` quando `models/engines/<id>.json` declara `visao` (se o texto já estiver pronto e
            faltar só a torre de visão, baixa apenas os ~852 MiB via `extrair_torre_visao_qwen4`). Por último, quando o
            catálogo tem `converter.mtp` e a pasta ainda não tem esse MTP, `atualizar_mtp` o troca no lugar; numa pasta
            já completa, é a única coisa baixada. O espaço em disco já foi conferido pelo `pull` para todos os escolhidos.
    """
    from . import pacote

    print(f"\n{escolhido['name']}  (API model id when served: {escolhido['api_id']})")
    conversor = escolhido.get("converter")
    destino = raiz / escolhido["id"]
    extrair_visao = _modelo_exige_visao_no_pull(escolhido)
    destino_visao = destino / pacote.SUBPASTA_VISAO_PESOS
    shard_visao = destino_visao / pacote.NOME_SHARD_VISAO
    formato_visao_pull = "vit_g14" if escolhido.get("model_type") == "muse_glimmer" else (
        "pixtral" if escolhido.get("model_type") == "nemochonk" else "qwen"
    )
    texto_pronto = pesos_prontos(destino, escolhido)
    falta_visao = conversor is not None and texto_pronto and extrair_visao and not pacote.validar_shard_visao(shard_visao, formato=formato_visao_pull)[0]
    falta_dflash2 = texto_pronto and _dflash2_pendente_no_pull(destino, escolhido)
    troca_shared = conversor is not None and texto_pronto and (not pular_shared) and _shared_expert_pendente_no_pull(destino, escolhido)
    troca_mtp = conversor is not None and texto_pronto and _mtp_pendente_no_pull(destino, escolhido)
    so_incremental = texto_pronto and (falta_visao or falta_dflash2 or troca_shared or troca_mtp)
    if troca_shared:
        # A migração muda os bancos de pesos que o motor pede, e um residente carregado antes dela não os tem.
        from .converters.recibo_qwen4 import apenas_recibo_v2_pendente
        from .residente import consultar_residentes_vivos, processo_posix_com_pesos
        em_uso = next((r["identidade_servidor_controle"]["PID"]
                       for r in consultar_residentes_vivos(PASTA_DADOS_RESIDENTE).values()
                       if Path(r["contrato_carga"]["pesos"]).resolve() == destino.resolve()), None)
        if em_uso is None:
            em_uso = processo_posix_com_pesos(destino)
        if em_uso is not None and not apenas_recibo_v2_pendente(destino):
            raise SystemExit(f"cannot update the weights in {destino} while a resident is using them (PID {em_uso}): "
                             "unload it first with 'napkin resident --stop'")
    if conversor is not None:
        tipo_conv = conversor.get("type") if isinstance(conversor, dict) else None
        if tipo_conv != "qwen4_mxfp4_plefp8":
            raise SystemExit(f"{escolhido['id']}: unsupported converter type {tipo_conv!r} in {CATALOGO}")
        resumo_conv = conversor.get("summary") or "Streaming conversion to engine format (NumPy only, no PyTorch)."
        if falta_visao:
            print("Vision tower: streaming 333 BF16 visual tensors (~852 MiB) without re-downloading text weights.")
        if troca_shared:
            print("shared_expert BF16 upgrade: streaming 120 BF16 trunk tensors (~240 MiB download) in place without re-downloading text weights.")
        if troca_mtp:
            print(f"MTP update: only the MTP weights of {conversor['mtp']['huggingface']} are downloaded "
                  f"({conversor['mtp']['size_gb']} GB). More drafted tokens are accepted; the answers do not change.")
        if not texto_pronto:
            print(f"Conversion: {resumo_conv}")
    elif falta_dflash2:
        tam_df2_txt = f"~{_tamanho_dflash2_modelo_gb(escolhido):g} GB"
        print(f"DFlash2 drafter: downloading official assistant checkpoint ({tam_df2_txt}) without re-downloading main weights.")
    tam_df2_prompt = f"~{_tamanho_dflash2_modelo_gb(escolhido):g} GB"
    if falta_visao:
        extras = []
        if falta_dflash2:
            extras.append(f"DFlash2 drafter ({tam_df2_prompt})")
        if troca_shared:
            extras.append("shared_expert BF16 upgrade (~0.25 GB)")
        if troca_mtp:
            extras.append(f"the new MTP weights ({conversor['mtp']['size_gb']} GB)")
        mais_txt = (" and " + ", ".join(extras)) if extras else ""
        prompt_confirmacao = f"Download vision tower for {escolhido['huggingface']}{mais_txt}? [y/N] "
    elif falta_dflash2:
        prompt_confirmacao = f"Download DFlash2 drafter for {escolhido['id']} ({tam_df2_prompt})? [y/N] "
    elif troca_shared:
        mais_mtp = f" and the new MTP weights ({conversor['mtp']['size_gb']} GB)" if troca_mtp else ""
        prompt_confirmacao = f"Upgrade shared_expert weights of {escolhido['id']} to BF16 (~0.25 GB){mais_mtp}? [y/N] "
    elif troca_mtp:
        prompt_confirmacao = f"Update the MTP weights of {escolhido['id']}? [y/N] "
    elif conversor is not None:
        prompt_confirmacao = f"Download and convert {escolhido['huggingface']}? [y/N] "
    else:
        prompt_confirmacao = f"Download {escolhido['huggingface']}? [y/N] "
    if perguntar and input(prompt_confirmacao).strip().lower() != "y":
        return None
    falha_mtp = None
    if conversor is not None:
        try:
            from .converters import conversor_qwen4
        except ModuleNotFoundError as erro:
            if erro.name == "numpy":
                raise SystemExit(
                    "numpy is required to convert this checkpoint (no PyTorch needed): "
                    "run installer/install.ps1 or 'pip install numpy'"
                ) from None
            raise
        try:
            if so_incremental:
                if falta_visao:
                    conversor_qwen4.extrair_torre_visao_qwen4(
                        destino_visao,
                        repositorio=escolhido["huggingface"],
                        revisao=conversor["revision"],
                    )
                if troca_shared:
                    conversor_qwen4.atualizar_shared_expert_bf16(
                        destino,
                        repositorio=escolhido["huggingface"],
                        revisao=conversor["revision"],
                    )
            else:
                conversor_qwen4.converter_qwen4(
                    destino,
                    repositorio=escolhido["huggingface"],
                    revisao=conversor["revision"],
                    pasta_visao=destino_visao if extrair_visao else None,
                )
        except urllib.error.HTTPError as erro:
            if erro.code in (401, 403):
                raise SystemExit(
                    f"Hugging Face denied access to {escolhido['huggingface']} (HTTP {erro.code}): "
                    "set HF_TOKEN and try again"
                ) from None
            raise SystemExit(
                f"download failed for {escolhido['huggingface']} (HTTP {erro.code}): {erro.reason}"
            ) from None
        except urllib.error.URLError as erro:
            raise SystemExit(f"download failed for {escolhido['huggingface']}: {erro.reason}") from None
        except (RuntimeError, ValueError, OSError) as erro:
            mensagem = str(erro)
            if "conflicting conversion state" in mensagem:
                raise SystemExit(
                    f"{mensagem}; remove {destino / conversor_qwen4.NOME_ESTADO} (or {destino}) to start a fresh download"
                ) from None
            operacao = (
                "vision tower extraction"
                if (falta_visao and not troca_shared)
                else ("shared_expert BF16 upgrade" if (troca_shared and not falta_visao) else "conversion")
            )
            raise SystemExit(f"{operacao} failed for {escolhido['id']}: {mensagem}") from None
        if _mtp_pendente_no_pull(destino, escolhido):
            mtp = conversor["mtp"]
            try:
                conversor_qwen4.atualizar_mtp(destino, repositorio=mtp["huggingface"], revisao=mtp["revision"])
            except (RuntimeError, ValueError, OSError) as erro:
                falha_mtp = (f"MTP update failed for {escolhido['id']} ({mtp['huggingface']}): {erro}\n"
                             f"The model works without it, only slower. Run 'napkin pull {escolhido['id']}' again to update.")
                print(falha_mtp, flush=True)  # o `pull` repete no fim, mas uma etapa seguinte pode abortar antes
    else:
        from huggingface_hub import snapshot_download
        if not texto_pronto:
            snapshot_download(
                repo_id=escolhido["huggingface"],
                revision=escolhido.get("revision"),
                local_dir=destino,
            )
        drafter_raw = escolhido.get("drafter") if escolhido.get("model_type") == "muse_glimmer" else None
        if isinstance(drafter_raw, dict) and drafter_raw.get("huggingface") and _dflash2_pendente_no_pull(destino, escolhido):
            snapshot_download(
                repo_id=drafter_raw["huggingface"],
                revision=drafter_raw.get("revision"),
                local_dir=destino / "dflash2",
            )
    conferir_pesos(destino, f"run 'napkin pull {escolhido['id']}' again to resume the download")
    if extrair_visao:
        ok_visao, motivo_visao = pacote.validar_shard_visao(shard_visao, formato=formato_visao_pull)
        if not ok_visao:
            raise SystemExit(
                f"vision tower {shard_visao} is incomplete ({motivo_visao}): "
                f"run 'napkin pull {escolhido['id']}' again"
            )
    if _dflash2_pendente_no_pull(destino, escolhido):
        raise SystemExit(
            f"DFlash2 drafter in {destino / 'dflash2'} is missing or incomplete: "
            f"run 'napkin pull {escolhido['id']}' again"
        )
    molde_fim = pacote.molde_do_modelo(escolhido)
    pasta_pac_fim = PASTA_KERNELS_PADRAO / escolhido["id"]
    tem_motor_ou_release = bool(molde_fim.get("release")) or (
        not pacote.conferir_pacote(molde_fim, pasta_pac_fim, pasta_pesos=destino)
        and (pasta_pac_fim / NOME_EXECUTAVEL_RESIDENTE).is_file()
    )
    proximo = (f"napkin resident --model {escolhido['id']}" if raiz.resolve() == pasta_pesos_raiz().resolve()
               else f"napkin resident --weights {destino}")
    if tem_motor_ou_release:
        print(f"Weights ready in {destino}\nStart the engine with: {proximo}")
    else:
        print(f"Weights ready in {destino}\nBuild the engine locally with: napkin build {escolhido['id']} (then start with: {proximo})")
    return falha_mtp


EXEMPLOS_IMPORT = r"""examples (type .\napkin on Windows, ./napkin.sh on Linux):

  see what an import would do, without writing anything:
    napkin import yanauto/Qwen4-35B-A3B-Heretic --dry-run

  import it, then choose it in the menu of "napkin serve":
    napkin import yanauto/Qwen4-35B-A3B-Heretic

  add a LoRA to the official weights:
    napkin import Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA

  a repository with many GGUF files: take the Q8_0 one:
    napkin import unsloth/Qwen4-35B-A3B-GGUF --file Q8_0

  a folder or a file on this machine, with a name of your choice:
    napkin import D:\models\my-finetune --name My-Model
    napkin import D:\models\my-finetune-Q8_0.gguf --name My-Model

  load an imported model by its name, without the menu:
    napkin resident --fast --model my-model
    napkin serve --model my-model

The official model does not have to be downloaded: the import installs the engine by itself.
"""
"""Fim do `napkin import --help`."""


def montar_argumentos() -> argparse.ArgumentParser:
    """Monta o parser da linha de comando.

    @return argparse.ArgumentParser Parser com os subcomandos.
    @llmdoc Sem abreviação de opção em nenhum parser (`allow_abbrev=False`): só a grafia inteira declarada vale.
            `--weights-root` é a raiz dos pesos no `doctor` e no `pull` (cada modelo em `<raiz>/<id>`); `--weights` e
            `--kernels` do `resident` são a pasta de um modelo e só sobrescrevem as pastas padrão.
    """
    parser = argparse.ArgumentParser(prog="napkin", allow_abbrev=False,
                                     description="NAPKIN: LLM inference for AMD Ryzen AI Max.")
    sub = parser.add_subparsers(dest="comando", required=True, metavar="COMMAND")
    medico = sub.add_parser("doctor", allow_abbrev=False, help="check this machine")
    medico.add_argument("--weights-root", type=Path, default=None,
                        help="folder that holds the downloaded models, for the disk check "
                        "(default: NAPKIN_WEIGHTS_DIR, dados/config.json weights_dir, or weights/)")
    medico.add_argument("--model", help="check the memory against this model id only")
    medico.add_argument("--json", dest="json", action="store_true", default=False,
                        help="print machine and Unified Host Memory Mode readiness checks as deterministic JSON")
    medico.set_defaults(funcao=doctor)
    cfg_cmd = sub.add_parser("config", allow_abbrev=False,
                             help="print the weights folder in use and its source, or set it in dados/config.json "
                             "(ignored by git pull)")
    cfg_cmd.add_argument("--weights-dir", dest="weights_dir", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                         metavar="DIR", help="set the default weights root folder in dados/config.json")
    cfg_cmd.add_argument("--reset", action="store_true", help="remove weights_dir from dados/config.json (back to weights/)")
    cfg_cmd.set_defaults(funcao=config)
    from .atualizar import atualizar
    atualizacao = sub.add_parser("update", allow_abbrev=False,
                                 help="update NAPKIN, HTTP server and installed engines; restore active services")
    atualizacao.add_argument("--dry-run", action="store_true",
                             help="show pending updates without installing packages or stopping services")
    atualizacao.set_defaults(funcao=atualizar)
    puxar = sub.add_parser("pull", allow_abbrev=False, help="choose and download a model")
    puxar.add_argument("model", nargs="?", help=f"model id from models/catalog.json, or '{TODOS_MODELOS}' for every "
                       "model that fits (without it, a menu lets you choose). With the id of an imported model, only its engine")
    puxar.add_argument("--weights-root", type=Path, default=None,
                       help="download into <folder>\\<model id> "
                       "(default: NAPKIN_WEIGHTS_DIR, dados/config.json weights_dir, or weights/)")
    puxar.add_argument("--yes", action="store_true", help="download without asking")
    puxar.add_argument("--recommend-only", action="store_true", help="print the recommendation and stop")
    puxar.set_defaults(funcao=pull)
    trazer = sub.add_parser("import", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
                            epilog=EXEMPLOS_IMPORT,
                            help="convert another version of a supported model (fine-tune, merge, LoRA) to the engine format")
    trazer.add_argument("source", type=texto_nao_vazio,
                        help="folder or .gguf file on this machine, <owner>/<model> or URL of Hugging Face, "
                        "modelscope:<owner>/<model>, ollama:<model>, or an https link to a .gguf file")
    trazer.add_argument("--name", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                        help="model id in the API and in the menus (default: from the source)")
    trazer.add_argument("--file", action=OpcaoUnica, type=texto_nao_vazio, default=None, metavar="GGUF",
                        help="which GGUF of the source to use, by its name or part of it (default: the best one)")
    trazer.add_argument("--allow-lossy", dest="allow_lossy", action="store_true",
                        help="accept a source with 3 bits per weight or less")
    trazer.add_argument("--dry-run", action="store_true", help="show the plan and write nothing")
    trazer.add_argument("--yes", action="store_true", help="import without asking")
    trazer.set_defaults(funcao=importar)
    compilar = sub.add_parser("build", allow_abbrev=False,
                              help=f"compile the engine of a model into {PASTA_KERNELS_PADRAO}\\<model id> (developers)")
    compilar.add_argument("model", help="model id from models/catalog.json")
    compilar.add_argument("--dry-run", action="store_true", help="find the tools and print the compiler commands")
    compilar.add_argument("--yes", action="store_true",
                          help="install the ROCm files needed for compiling, if missing, without asking")
    compilar.set_defaults(funcao=build)
    residente = sub.add_parser("resident", allow_abbrev=False,
                               help="load the weights on the GPU and keep them there")
    residente.add_argument("--model", dest="model", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="ID", help="model id (default: the only model downloaded into "
                           f"{PASTA_PESOS_PADRAO}, a menu when there are several, or the model of --weights)")
    residente.add_argument("--weights", dest="weights", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="DIR", help=f"weights folder (default: {PASTA_PESOS_PADRAO}\\<model id>); passed "
                           "verbatim, so the engine config must use the same text")
    residente.add_argument("--kernels", dest="kernels", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="DIR", help=f"engine build folder with {NOME_EXECUTAVEL_RESIDENTE} and "
                           f"{NOME_DLL_MOTOR} (default: {PASTA_KERNELS_PADRAO}\\<model id>)")
    residente.add_argument("--fast", dest="fast", action=OpcaoUnica, nargs=0, const=True, default=False,
                           help="opt-in fast mode: requantize validated GDN/QSA/MTP dense projections to MXFP4 W4A16 "
                           "at load time (uses fast_mode from models/catalog.json; same weights on disk)")
    residente.add_argument("--eco-mode", dest="eco_mode", action="store_true", default=False,
                           help="opt-in <= 40 W eco profile (by default verifies <= 40 W in read-only mode; combine with "
                           "--apply-system-power to switch the host OS power profile automatically and restore it on unload; "
                           "works in Normal and --fast on qwen4-35b-a3b and muse-glimmer-1.5, implies --fast on "
                           "qwen3.8-flash-next and mistral-5-nano)")
    residente.add_argument("--apply-system-power", dest="apply_system_power", action="store_true", default=False,
                           help="with --eco-mode: switch the host OS power profile to power-saving mode while loaded "
                           "(works on any Windows 11 PC without G-Helper and on any Linux system) and restore the "
                           "previous OS power mode on unload")
    residente.add_argument("--no-npu", dest="no_npu", action="store_true", default=False,
                           help="run 100%% on the GPU without touching the XDNA 2 NPU (skips XRT/amdxdna initialization "
                           "and host-pinned NPU buffers; enabled automatically on older Windows Strix Halo AGESA <= 1.0.0.2)")
    residente.add_argument("--force-npu", dest="force_npu", action="store_true", default=False,
                           help="force XDNA 2 NPU acceleration even if Strix Halo BIOS/FCLK safety checks detect "
                           "affected firmware")
    residente.add_argument("--foreground", action="store_true",
                           help="keep the resident attached to this window until Ctrl+C (default: it stays loaded "
                           "in the background and this command returns)")
    residente.add_argument("--stop", action="store_true",
                           help="unload the running resident and exit (other options are ignored)")
    residente.add_argument("--dry-run", action="store_true",
                           help="run every check, print the engine command line and stop")
    residente.set_defaults(funcao=resident)
    pacote = sub.add_parser("package", allow_abbrev=False,
                            help=f"install the engine package of a model into {PASTA_KERNELS_PADRAO}\\<model id>")
    pacote.add_argument("model", help="model id from models/catalog.json")
    pacote.add_argument("--source", required=True, metavar="DIR",
                        help="folder with the package layout (npu, draft-selection, dflash2)")
    pacote.add_argument("--weights", dest="weights", action=OpcaoUnica, type=Path, default=None, metavar="DIR",
                        help=f"weights folder for extracting/copying the vision tower (default: {PASTA_PESOS_PADRAO}\\<model id>)")
    pacote.add_argument("--record", action="store_true",
                        help="package authors: list the files of --source, with SHA-256, in models\\engines\\<id>.json")
    pacote.add_argument("--release", metavar="DIR", default=None,
                        help="package authors: write the GitHub Releases parts (< 2 GiB each, with SHA-256) of --source "
                        f"and the engine build in {PASTA_KERNELS_PADRAO}\\<model id> into a new DIR")
    pacote.add_argument("--tag", metavar="TAG", default=None,
                        help="with --release: release tag (default: engine-<model id>-v1)")
    pacote.set_defaults(funcao=package)
    servir = sub.add_parser("serve", allow_abbrev=False, help="start the HTTP server")
    servir.add_argument("modelos_posicionais", nargs="*", metavar="MODEL",
                        help="models to load and serve on the same HTTP port; others can be loaded later on the dashboard")
    registrar_traducoes(servir, TRADUCOES_SERVIDOR)
    servir.add_argument("--context", dest="contexto", action=OpcaoUnica, type=inteiro_positivo, default=None,
                        metavar="N", help="with --model: tokens per slot (default: the largest the engine "
                        "offer for --slots that fits this machine's free GPU memory and RAM)")
    servir.add_argument("--kv-cache", dest="kv_cache", action=OpcaoUnica, choices=("bf16", "fp8"), default=None,
                        help="with --model: QSA KV cache format: bf16 (default, bit-exact) or fp8 (opt-in OCP FP8 "
                        "E4M3FN, ~50%% KV memory savings); with no --model, the menu asks")
    servir.add_argument("--kv-pool", dest="kv_pool", action=OpcaoUnica, type=inteiro_positivo, default=None,
                        metavar="TOKENS", help="with --model: total shared dynamic QSA KV pool capacity in tokens "
                        "(multiple of 16, e.g. 786432 for Flash-Next 4x262k/4x512k or 2097152 for Qwen4 4x512k/4x1M)")
    servir.add_argument("--kv-lazy", dest="kv_lazy", action="store_true", default=False,
                        help="with --model: the QSA KV pool only reserves its addresses and takes memory as its pages "
                        "are handed out (HIP virtual memory; without it the pool is allocated whole)")
    servir.add_argument("--yarn", dest="yarn", action="store_true", default=False,
                        help="with --model: opt-in YaRN RoPE scaling for contexts above native max_position_embeddings "
                        "(e.g. 524288 on Qwen3.8-Flash-Next; not needed on Qwen4-35B-A3B which is 1M native)")
    servir.add_argument("--eco-mode", dest="eco_mode", action="store_true", default=False,
                        help="opt-in <= 40 W eco profile (by default verifies <= 40 W in read-only mode; combine with "
                        "--apply-system-power to switch the host OS power profile automatically and restore it on unload)")
    servir.add_argument("--apply-system-power", dest="apply_system_power", action="store_true", default=False,
                        help="with --eco-mode: switch the host OS power profile to power-saving mode while loaded "
                        "(works on any Windows 11 PC without G-Helper and on any Linux system) and restore the "
                        "previous OS power mode on unload")
    servir.add_argument("--no-npu", dest="no_npu", action="store_true", default=False,
                        help="serve 100%% on the GPU without touching the XDNA 2 NPU (requires a --no-npu resident, "
                        "or boots co-resident engines in --no-npu mode)")
    servir.add_argument("--force-npu", dest="force_npu", action="store_true", default=False,
                        help="force XDNA 2 NPU acceleration even if Strix Halo BIOS/FCLK safety checks detect "
                        "affected firmware")
    servir.add_argument("--no-memory-check", dest="no_memory_check", action="store_true",
                        help="with --model, package authors: serve a slots x context the template has not measured "
                        "yet (the engine fails at start if it does not fit)")
    servir.add_argument("--stop-resident-on-exit", dest="stop_resident_on_exit", action="store_true", default=False,
                        help="stop running napkin-resident process(es) and release all GPU/NPU memory when the server exits")
    servir.add_argument("--lemonade", dest="lemonade", action="store_true", default=False,
                        help="run as a managed Lemonade Server (lemond) backend subprocess: implies "
                        "--stop-resident-on-exit, binds to 127.0.0.1 by default, and accepts Lemonade model aliases")
    servir.add_argument("--auto-pull", dest="auto_pull", action="store_true", default=False,
                        help="automatically download missing model weights and engine package before serving")
    servir.add_argument("--dry-run", action="store_true", help="print the server command line and stop")
    servir.set_defaults(funcao=serve)
    from .lemonade import registrar_subcomando_lemonade
    registrar_subcomando_lemonade(sub)
    return parser


def principal() -> int:
    """Executa o subcomando pedido.

    @return int Código de saída.
    @llmdoc Ponto de entrada do comando `napkin` e de `python -m napkin`. No Linux sob `sudo`, devolve a `SUDO_USER` o
            dono de diretórios e arquivos criados em `dados/` na saída para não bloquear execuções seguintes sem `sudo`.
    """
    argumentos = montar_argumentos().parse_args()
    try:
        return argumentos.funcao(argumentos)
    finally:
        if not eh_windows():
            with contextlib.suppress(Exception):
                from . import seguranca_npu as modulo_seguranca_npu

                modulo_seguranca_npu.preservar_dono_arvore_sudo_linux(PASTA_DADOS_RESIDENTE.parent)


if __name__ == "__main__":
    sys.exit(principal())
