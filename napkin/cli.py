"""NAPKIN command line: check the machine, download models, install the engine build, run the resident and serve.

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
- `convert`: converter um ajuste (fine-tune) do Qwen4-35B-A3B em BF16 do Hugging Face para uma pasta de pesos própria,
  conferindo a arquitetura antes do download (`conversor_ajuste_qwen4.py`);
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
import ctypes
import importlib.util
import json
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
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_scale",
)
"""Tensores que o índice dos safetensors precisa ter no formato que o motor carrega: a escala FP8 da tabela n-gram e
a escala MXFP4 do expert compartilhado (iguais nos dois modelos; sem eles o checkpoint é o cru, não convertido)."""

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

LIMITE_POTENCIA_W = 85
"""Limite de potência (SPL, sPPT e fPPT) em que os números do README foram medidos."""

PLANO_ALTO_DESEMPENHO = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
"""GUID do plano de energia "High performance" do Windows."""

PAGINACAO_MINIMA_GB = 64
"""Arquivo de paginação mínimo recomendado para carregar os pesos sem falha."""

CHAVE_CLASSE_VIDEO = r"HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000"
"""Chave do registro com `HardwareInformation.qwMemorySize` do primeiro adaptador de vídeo."""


TODOS_MODELOS = "all"
"""Argumento de `napkin pull` que baixa todos os modelos que cabem."""

DISCO_VISAO_GB = 3
"""Espaço livre mínimo (em GB) verificado no `pull` quando só a torre de visão falta baixar (~0,85 GiB do shard +
piso de segurança de 2,0 GiB exigido por `extrair_torre_visao_qwen4`)."""

TAMANHO_VISAO_GB = 1
"""Tamanho aproximado de download da torre de visão (~852 MiB), exibido no menu do `pull`."""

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
             "resident. Default: the model of the running resident; with no resident, a menu of the downloaded "
             "models and the mode, which then loads the chosen one; the menu also asks the slots (only those that "
             "fit) and the KV cache unless --slots, --context or --kv-cache is given. The web chat can then switch "
             "model, mode and profile live (the server restarts in this console)", texto_nao_vazio,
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
    """Entrada do catálogo de um id de modelo.

    @param identificador Id do modelo (`models/catalog.json`).
    @return dict Entrada do catálogo.
    @throws SystemExit Se o id não existir, com a lista dos ids aceitos.
    @llmdoc Único ponto que traduz `--model` e o argumento do `pull` em entrada do catálogo.
    """
    modelos = carregar_catalogo()
    modelo = next((m for m in modelos if m["id"] == identificador), None)
    if modelo is None:
        raise SystemExit(f"unknown model: {identificador} (known: {', '.join(m['id'] for m in modelos)})")
    return modelo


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
    @llmdoc Fonte única consultada por `doctor`, `pull`, `resident`, `package`, `serve` e `napkin.troca`.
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
        return modelo

    config = ler_json_pesos(pasta / "config.json", como_corrigir)
    tipo = config.get("model_type")
    modelo = next((m for m in modelos if m["model_type"] == tipo), None)
    if modelo is None:
        raise SystemExit(f"{pasta / 'config.json'} has model_type {tipo!r}, which NAPKIN does not serve (supported: "
                         f"{', '.join(m['id'] for m in modelos)})")
    baixar = f"download {modelo['huggingface']} with 'napkin pull {modelo['id']}'"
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
    return modelo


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
    baixados = [m for m in carregar_catalogo() if (raiz_pesos / m["id"]).is_dir()]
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
    pasta = kernels_dados if kernels_dados is not None else str(PASTA_KERNELS_PADRAO / modelo["id"])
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
    executavel = resolver_kernels(modelo, argumentos.kernels)
    opcoes = [f"controle=napkin-{secrets.token_hex(16)}", f"contexto={modelo['context_max']}", "manter_vivo=1",
              "mxfp4_delta_e8m0=1"]
    modo_gdn = 0
    if argumentos.fast:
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
            sair, evitando engolir sinais durante etapas posteriores (ex.: `executar_troca`).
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
        return modulo_residente.parar_residente(PASTA_DADOS_RESIDENTE)
    argv, modelo, modo_gdn = argv_residente(argumentos)
    if argumentos.dry_run:
        print(_formatar_comando(argv))
        return 0
    motor_dll = os.path.join(os.path.dirname(argv[0]), NOME_DLL_MOTOR)
    return modulo_residente.rodar_residente(argv, modelo=modelo, pasta_dados=PASTA_DADOS_RESIDENTE,
                                            motor_dll=motor_dll, gdn_mxfp4=modo_gdn,
                                            primeiro_plano=argumentos.foreground)


def npu_disponivel(estado_residente: dict | None = None) -> tuple[bool, str]:
    """Verifica se a NPU e o runtime XRT estão disponíveis para a rota `NPU_entrada`.

    @param estado_residente Bloco `estado` do registro do residente vivo, ou None.
    @return tuple[bool, str] `(True, "")` quando NPU e XRT estão presentes; `(False, motivo)` quando comprovadamente
            ausentes (sem driver/dispositivo NPU, sem `xrt-smi.exe` ou sem `xrt_coreutil.dll`).
    @throws SystemExit Se `xrt-smi.exe` e `xrt_coreutil.dll` estiverem presentes mas a consulta WMI/PowerShell falhar
            (erro transitório), recusando degradar silenciosamente para `GPU_declarada`.
    @llmdoc Primeiro checa sinais locais baratos e determinísticos: `npu_xrt_disponivel` do residente, plataforma
            Windows, existência de `System32\\AMD\\xrt-smi.exe` e carga de `xrt_coreutil.dll` (quando o registro veio
            de um residente antigo sem o campo `npu_xrt_disponivel`). Só com ambos presentes consulta `conferir_npu()`
            via WMI: ausência do dispositivo NPU devolve `(False, motivo)`, enquanto erro transitório do PowerShell/WMI
            falha alto (`SystemExit`) orientando passar `--no-npu` se quiser forçar GPU pura.
    """
    if isinstance(estado_residente, dict) and estado_residente.get("npu_xrt_disponivel") is False:
        return False, "xrt_coreutil.dll was not loaded by the resident"
    if os.name != "nt":
        return False, "AMD NPU XRT runtime is only available on Windows"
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
            f"could not verify NPU availability via Windows WMI ({erro}); "
            "retry or pass --no-npu to run GPU-only (GPU_declarada)"
        )
    if resultado.estado == "fail":
        return False, resultado.mensagem
    return True, ""


def configuracao_do_modelo(modelo_id: str, vagas_pedidas: int | None, contexto_pedido: int | None,
                           conferir_memoria: bool, kv_cache: str | None = None,
                           no_npu: bool = False, kv_pool: int | None = None,
                           usar_yarn: bool = False) -> tuple[Path, int]:
    """Monta a configuração do motor real de `serve --model` para o residente vivo.

    @param modelo_id Id do catálogo.
    @param vagas_pedidas `--slots`, ou None para as vagas padrão do molde.
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe com essas vagas.
    @param conferir_memoria Falso com `--no-memory-check` (quem mede uma combinação nova).
    @param kv_cache Formato do KV cache QSA (`"bf16"` padrão δ=0 ou `"fp8"` opt-in OCP FP8 E4M3FN).
    @param no_npu Verdadeiro com `--no-npu` (força `GPU_declarada` sem consultar a NPU); falso (padrão) detecta
           automaticamente via `npu_disponivel(estado)` e cai para `GPU_declarada` com aviso em `stderr` quando a NPU
           estiver ausente.
    @return tuple[Path, int] A configuração gerada em `dados/motor` e as vagas.
    @throws SystemExit Modelo sem molde ou com o pacote incompleto, sem residente vivo, residente de outro modelo, sem
            `manter_vivo` ou Delta-E8M0, com um modo `gdn_mxfp4` que não é o normal nem o `fast_mode` do catálogo, ou
            combinação (vagas, contexto) fora do molde ou que não cabe na memória (`pacote.escolher_combinacao`).
    @llmdoc O modo sai do `estado` gravado no registro pelo `resident` (`gdn_mxfp4_modo`): 0 = normal, o `fast_mode`
            do catálogo = fast. O residente vivo é conferido pelo PID e pela criação (`residente_registrado_vivo`). A
            memória livre da GPU é a do `estado.pronto.livre_GPU` do registro (o residente logo depois da carga). Sem
            a conferência, a combinação ainda precisa existir no molde, e o contexto padrão é o maior delas.
            Na rota `GPU_declarada` (`no_npu=True` ou fallback), o motor não reserva `extrasE3` nem BOs XRT na GPU,
            reutilizando os buffers de prefill GPU já existentes; portanto a memória medida no
            molde para `NPU_entrada` é um teto conservador válido para `GPU_declarada`.
    """
    from . import pacote
    from . import residente as modulo_residente
    modelo = modelo_por_id(modelo_id)
    molde = pacote.carregar_molde(modelo["id"])
    pasta_pacote = PASTA_KERNELS_PADRAO / modelo["id"]
    registro = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    pasta_pesos_reg = None
    if modulo_residente.residente_registrado_vivo(registro) is not None:
        dados_pre = json.loads(registro.read_text(encoding="utf-8"))
        if dados_pre.get("modelo") == modelo["id"]:
            pesos_str = (dados_pre.get("contrato_carga") or {}).get("pesos")
            if pesos_str:
                pasta_pesos_reg = Path(pesos_str)
    faltas = pacote.conferir_pacote(molde, pasta_pacote, pasta_pesos=pasta_pesos_reg)
    if faltas:
        raise SystemExit(f"the engine of {modelo['id']} is incomplete in {pasta_pacote} ({len(faltas)} missing, e.g. "
                         f"{faltas[0]}): install it with 'napkin pull {modelo['id']}'")
    if modulo_residente.residente_registrado_vivo(registro) is None:
        raise SystemExit(f"no resident is running: load the weights first with 'napkin resident --model "
                         f"{modelo['id']}' (add --fast for the fast mode)")
    dados = json.loads(registro.read_text(encoding="utf-8"))
    if dados.get("modelo") != modelo["id"]:
        raise SystemExit(f"the running resident holds {dados.get('modelo')}, not {modelo['id']}: unload it with "
                         f"'napkin resident --stop' and load {modelo['id']}")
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
    kv_efetivo = kv_cache if kv_cache is not None else pacote.kv_cache_padrao(molde)
    if conferir_memoria:
        livre_gpu = (estado.get("pronto") or {}).get("livre_GPU")
        if not isinstance(livre_gpu, int):
            raise SystemExit(f"the registry {registro} has no free GPU memory (estado.pronto.livre_GPU): restart the "
                             "resident with this version")
        vagas, contexto = pacote.escolher_combinacao(molde, vagas_pedidas, contexto_pedido, livre_gpu,
                                                     memoria_host_livre(), kv_cache=kv_efetivo,
                                                     kv_pool_tokens=kv_pool, incluir_yarn=usar_yarn)
    else:
        vagas = vagas_pedidas if vagas_pedidas is not None else molde["vagas_padrao"]
        candidatas = [c for v, c in pacote.combinacoes(molde, incluir_yarn=usar_yarn)
                      if v == vagas and (contexto_pedido is None or c == contexto_pedido)]
        if not candidatas:
            raise SystemExit(f"{modelo['id']} has no engine profile for {vagas} slot(s)"
                             f"{f' of {contexto_pedido} tokens' if contexto_pedido else ''}")
        contexto = candidatas[0]
    molde_usa_npu = (molde.get("lote") or {}).get("lote_rota") == "NPU_entrada"
    if no_npu:
        efetivo_npu = False
    elif molde_usa_npu:
        disponivel, motivo = npu_disponivel(estado)
        if not disponivel:
            print(f"napkin: warning: NPU unavailable ({motivo}); falling back to GPU-only prefill (GPU_declarada). "
                  "Pass --no-npu to skip this check.", file=sys.stderr, flush=True)
            efetivo_npu = False
        else:
            efetivo_npu = True
    else:
        efetivo_npu = True
    configuracao = pacote.montar_configuracao(molde, registro, dados, vagas, contexto, pasta_pacote,
                                              PASTA_DADOS_MOTOR, gdn, modo, kv_cache=kv_efetivo, usar_npu=efetivo_npu,
                                              kv_pool_tokens=kv_pool, usar_yarn=usar_yarn)
    etiqueta_kv = ", FP8 KV cache" if kv_efetivo == "fp8" else ""
    etiqueta_pool = f", KV pool {kv_pool:,}" if kv_pool is not None else ""
    etiqueta_yarn = ", YaRN" if usar_yarn else ""
    etiqueta_npu = ", no NPU" if not efetivo_npu else ""
    print(f"Serving {modelo['name']} ({modo} mode{etiqueta_kv}{etiqueta_pool}{etiqueta_yarn}{etiqueta_npu}, "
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
    ok, _ = pacote.validar_shard_visao(pasta / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO)
    return not ok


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
    modelo = modelo_por_id(argumentos.model)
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


def escolher_modelo_servido(ensaio: bool) -> str:
    """Escolhe o modelo do `serve` sem `--model`: o do residente vivo ou, sem residente, o do menu, já carregado.

    @param ensaio Verdadeiro com `--dry-run`: não sobe o residente.
    @return str Id do modelo a servir.
    @throws SystemExit Os de `escolher_modelo_baixado`; sem residente vivo no `--dry-run`; sem terminal interativo para
            perguntar o modo; resposta de modo fora da lista; falha ao subir o residente.
    @llmdoc Com o residente vivo, serve o modelo do registro dele (`dados\\residente\\compartilhado.json`), no modo em
            que foi carregado, sem perguntar. Sem residente, escolhe o modelo por `escolher_modelo_baixado`, pergunta o
            modo quando o catálogo tem `fast_mode` (Enter = fast) e sobe o residente em segundo plano pelo próprio
            `napkin resident`, com as opções padrão dele.
    """
    from . import residente as modulo_residente
    registro = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modulo_residente.residente_registrado_vivo(registro) is not None:
        modelo_id = json.loads(registro.read_text(encoding="utf-8"))["modelo"]
        print(f"Serving {modelo_id}, the model loaded in the running resident", flush=True)
        return modelo_id
    if ensaio:
        raise SystemExit("no resident is running: start one with 'napkin resident' (or run 'napkin serve' without "
                         "--dry-run to choose a model and load it)")
    modelo = escolher_modelo_baixado()
    opcoes = ["resident", "--model", modelo["id"]]
    if modelo.get("fast_mode") is not None:
        if not sys.stdin.isatty():
            raise SystemExit(f"no resident is running: start one with 'napkin resident --model {modelo['id']}' "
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


def perguntar_vagas(modelo_id: str) -> int:
    """Pergunta as vagas do `serve` sem `--model`, oferecendo só as que cabem na memória livre.

    @param modelo_id Id do modelo já carregado no residente vivo.
    @return int Vagas escolhidas (Enter = 1, ou a menor que cabe).
    @throws SystemExit Nenhuma quantidade de vagas cabe; resposta fora da lista.
    @llmdoc "Cabe" é o mesmo critério do `serve` (`pacote.escolher_combinacao` com o maior contexto daquelas vagas,
            a GPU livre do registro do residente e a RAM livre agora), medido com o KV em `bf16`. O contexto segue
            automático: o maior que cabe com as vagas escolhidas.
    """
    from . import pacote
    from . import residente as modulo_residente
    molde = pacote.carregar_molde(modelo_id)
    dados = json.loads((PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO).read_text(encoding="utf-8"))
    livre_gpu = ((dados.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
    if not isinstance(livre_gpu, int):
        raise SystemExit("the resident registry has no free GPU memory (estado.pronto.livre_GPU): restart the "
                         "resident with this version")
    livre_host = memoria_host_livre()
    cabem = []
    for vagas in sorted({v for v, _ in pacote.combinacoes_medidas(molde)}):
        try:
            pacote.escolher_combinacao(molde, vagas, None, livre_gpu, livre_host)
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


def perguntar_kv_cache(modelo_id: str | None = None) -> str:
    """Pergunta o formato do KV cache do `serve` sem `--model`, respeitando `kv_cache_padrao` do molde.

    @param modelo_id Id do modelo escolhido (quando informado, consulta o molde para padrões e formatos aceitos).
    @return str Formato selecionado (`"bf16"` ou `"fp8"`).
    @throws SystemExit Resposta fora da lista.
    @llmdoc Quando o molde aceita apenas um formato (ex.: `mistral-5-nano`, nativo `fp8`), devolve-o direto sem
            oferecer `bf16` (que o motor recusaria). Quando aceita ambos, coloca `kv_cache_padrao` como opção `[1]`.
    """
    from . import pacote
    molde = pacote.carregar_molde(modelo_id) if modelo_id else {}
    suportados = pacote.kv_caches_suportados(molde) if molde else ("bf16", "fp8")
    padrao = pacote.kv_cache_padrao(molde) if molde else "bf16"
    if len(suportados) == 1:
        etiqueta = f" (native for {modelo_id})" if modelo_id else ""
        print(f"KV cache: {suportados[0]}{etiqueta}")
        return suportados[0]
    ordenadas = (padrao,) + tuple(k for k in suportados if k != padrao)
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


def serve(argumentos: argparse.Namespace) -> int:
    """Sobe o servidor HTTP com as opções traduzidas.

    @param argumentos Opções de `napkin serve`.
    @return int Código de saída do servidor, ou 0 no `--dry-run`.
    @throws SystemExit Sem o pacote do servidor HTTP (`exigir_pacote_servidor`, menos no `--dry-run`), sem o módulo do
            servidor, ou pelas conferências de `configuracao_do_modelo`.
    @llmdoc Fica em primeiro plano até Ctrl+C. Com `--model`, a configuração gerada vira o `--engine-config` (também no
            `--dry-run`, que grava os arquivos de `dados/motor` e mostra a linha de comando). Sem `--model`,
            `--engine-config` nem `--simulated`, o modelo vem de `escolher_modelo_servido` e segue como `--model`;
            num terminal interativo e fora do `--dry-run`, o menu pergunta ainda as vagas (sem `--slots` nem
            `--context`) e o KV cache (sem `--kv-cache`). Sem terminal, ficam os padrões. Com o modelo do residente
            (`--model` ou o menu), o servidor roda sob este processo com o catálogo da troca (`napkin.troca`): quando
            o `/chat` pede outro modelo, modo ou perfil, o servidor sai com `CODIGO_SAIDA_TROCA`, a troca é feita aqui
            (`executar_troca`) e o servidor sobe de novo no mesmo console, com o mesmo KV cache.
    """
    if not argumentos.dry_run:
        exigir_pacote_servidor()
    if argumentos.modelo_servido is None and argumentos.motor_configuracao is None and not argumentos.motor_simulado:
        argumentos.modelo_servido = escolher_modelo_servido(argumentos.dry_run)
        if sys.stdin.isatty() and not argumentos.dry_run:
            if argumentos.vagas is None and argumentos.contexto is None:
                argumentos.vagas = perguntar_vagas(argumentos.modelo_servido)
            if argumentos.kv_cache is None:
                argumentos.kv_cache = perguntar_kv_cache(argumentos.modelo_servido)
    if argumentos.modelo_servido is None and (argumentos.contexto is not None or argumentos.no_memory_check
                                              or argumentos.kv_cache is not None or argumentos.no_npu
                                              or argumentos.kv_pool is not None or argumentos.yarn):
        raise SystemExit("--context, --kv-cache, --kv-pool, --yarn, --no-memory-check and --no-npu need --model")
    if argumentos.modelo_servido is not None:
        argumentos.motor_configuracao, argumentos.vagas = configuracao_do_modelo(
            argumentos.modelo_servido, argumentos.vagas, argumentos.contexto, not argumentos.no_memory_check,
            kv_cache=argumentos.kv_cache, no_npu=bool(argumentos.no_npu),
            kv_pool=argumentos.kv_pool, usar_yarn=bool(argumentos.yarn))
    principal_servidor = PASTA_SERVIDOR.joinpath(*MODULO_SERVIDOR.split("."), "__main__.py")
    ausente = "the HTTP server is not in this package yet"
    if argumentos.modelo_servido is None or argumentos.dry_run:
        return executar_ou_mostrar(argv_servidor(argumentos), principal_servidor, ausente, PASTA_SERVIDOR,
                                   argumentos.dry_run)
    from . import troca as modulo_troca
    ambiente = dict(os.environ, **{modulo_troca.VARIAVEL_CATALOGO: str(modulo_troca.CAMINHO_CATALOGO),
                                   modulo_troca.VARIAVEL_LANCADOR: "1"})
    while True:
        modulo_troca.escrever_catalogo(argumentos.vagas, kv_cache=argumentos.kv_cache,
                                       kv_pool=argumentos.kv_pool, usar_yarn=bool(argumentos.yarn))
        codigo = executar_ou_mostrar(argv_servidor(argumentos), principal_servidor, ausente, PASTA_SERVIDOR, False,
                                     ambiente=ambiente)
        if codigo != modulo_troca.CODIGO_SAIDA_TROCA:
            return codigo
        modulo_troca.executar_troca(argumentos)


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
    saida = subprocess.run([executavel, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", comando],
                           capture_output=True, text=True, check=False)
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
    """Confere a GPU Radeon 8060S (`gfx1151`) e o driver de vídeo/KFD.

    @return Resultado Falha sem a GPU; aviso com driver mais antigo que o testado.
    @llmdoc Windows lê Win32_VideoController; Linux lê `/dev/kfd` e a topologia KFD em `/sys/class/kfd`.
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
        if any(v == "110501" for v in alvos):
            return Resultado("GPU", "ok", "AMD gfx1151 (Radeon 8060S) via /dev/kfd")
        encontrados = ", ".join(alvos) or "none"
        return Resultado("GPU", "fail", f"gfx1151 not found in KFD topology (found: {encontrados})",
                         "NAPKIN targets AMD Ryzen AI Max (Strix Halo, gfx1151).")
    adaptadores = como_lista(powershell_json("Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion"))
    gpu = next((a for a in adaptadores if "8060S" in (a.get("Name") or "")), None)
    if gpu is None:
        nomes = ", ".join(a.get("Name") or "?" for a in adaptadores) or "none"
        return Resultado("GPU", "fail", f"Radeon 8060S not found (found: {nomes})",
                         "NAPKIN targets AMD Ryzen AI Max (Strix Halo) with the Radeon 8060S.")
    driver = gpu["DriverVersion"]
    if versao(driver) < DRIVER_GPU_TESTADO:
        return Resultado("GPU", "warn", f"{gpu['Name']}, driver {driver}",
                         "Update the AMD graphics driver (tested: " + ".".join(map(str, DRIVER_GPU_TESTADO)) + ").")
    return Resultado("GPU", "ok", f"{gpu['Name']}, driver {driver}")


def conferir_npu() -> Resultado:
    """Confere a NPU, o driver dela e o XRT.

    @return Resultado No Windows, falha sem a NPU ou sem `xrt-smi`, aviso com driver mais antigo que o testado;
            no Linux, aviso (a Fase 1 opera em GPU pura via `GPU_declarada` sem exigir NPU).
    @llmdoc Windows lê Win32_PnPSignedDriver + `System32\\AMD\\xrt-smi.exe`; Linux verifica `/dev/accel/accel0`.
    """
    if not eh_windows():
        if Path("/dev/accel/accel0").exists():
            return Resultado("NPU", "warn", "/dev/accel/accel0 present (Linux NPU offload is planned for Phase 2; using GPU_declarada)",
                             "NAPKIN runs GPU-only on Linux (GPU_declarada) with full bit-exact parity.")
        return Resultado("NPU", "warn", "no /dev/accel/accel0 (running GPU-only via GPU_declarada)",
                         "No action needed for Linux GPU-only mode.")
    drivers = como_lista(powershell_json(
        "Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceName -eq 'NPU Compute Accelerator Device' }"
        " | Select-Object DeviceName, DriverVersion"))
    if not drivers:
        return Resultado("NPU", "fail", "NPU Compute Accelerator Device not found",
                         "Install the AMD NPU driver for Ryzen AI.")
    driver = drivers[0].get("DriverVersion")
    xrt = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "AMD" / "xrt-smi.exe"
    if not xrt.exists():
        return Resultado("NPU", "fail", f"driver {driver}, but {xrt} is missing", "Reinstall the AMD NPU driver (XRT).")
    try:
        versao_driver = versao(driver)
    except (ValueError, TypeError, AttributeError):
        return Resultado("NPU", "warn", f"driver {driver!r} (unrecognized version), XRT present",
                         "Update the AMD NPU driver (tested: " + ".".join(map(str, DRIVER_NPU_TESTADO)) + ").")
    if versao_driver < DRIVER_NPU_TESTADO:
        return Resultado("NPU", "warn", f"driver {driver}",
                         "Update the AMD NPU driver (tested: " + ".".join(map(str, DRIVER_NPU_TESTADO)) + ").")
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


def memoria_gpu_gb() -> float:
    """Lê a memória dedicada/alocável da GPU (divisão da memória unificada).

    @return float Gigabytes (`HardwareInformation.qwMemorySize` no Windows e no WSL2; VRAM+GTT no sysfs Linux).
    @throws RuntimeError Se o valor não existir, ou se o Windows não responder ao WSL2.
    @llmdoc No Linux em APUs unificadas soma `mem_info_vram_total` + `mem_info_gtt_total` do adaptador AMD (ou recorre
            a 50% da RAM física se o sysfs não estiver montado). No WSL2 a GPU é do Windows e a RAM do Linux é só a da
            máquina virtual, então a pergunta vai ao Windows.
    """
    if not eh_windows() and not gpu_do_windows():
        for dev in sorted(Path("/sys/class/drm").glob("card*/device")):
            vendor = dev / "vendor"
            if not vendor.is_file():
                continue
            if vendor.read_text(encoding="ascii", errors="replace").strip().lower() != "0x1002":
                continue
            vram = dev / "mem_info_vram_total"
            gtt = dev / "mem_info_gtt_total"
            if vram.is_file() or gtt.is_file():
                tot = (int(vram.read_text(encoding="ascii").strip()) if vram.is_file() else 0) + \
                      (int(gtt.read_text(encoding="ascii").strip()) if gtt.is_file() else 0)
                if tot > 0:
                    return tot / 2**30
        return memoria_host_total_gb() * 0.5
    bruto = powershell(f"(Get-ItemProperty '{CHAVE_CLASSE_VIDEO}').'HardwareInformation.qwMemorySize'")
    if not bruto:
        raise RuntimeError("GPU dedicated memory not found in the registry")
    return int(bruto) / 2**30


def memoria_fisica_gb() -> float:
    """Lê a RAM física instalada.

    @return float Gigabytes (Win32_PhysicalMemory no Windows e no WSL2; `/proc/meminfo` `MemTotal` + carveout UMA VRAM
            no Linux).
    @throws RuntimeError Se a consulta falhar, ou se o Windows não responder ao WSL2.
    @llmdoc Inclui a parte reservada para a GPU: é o total da memória unificada. No Linux bare-metal em APUs AMD
            (Strix Halo), o carveout UMA da BIOS (`mem_info_vram_total`) sai de `/proc/meminfo` `MemTotal`, então
            somar `mem_info_vram_total` recupera a RAM física real instalada (ex.: 64 GiB + 64 GiB = 128 GiB).
    """
    if not eh_windows() and not gpu_do_windows():
        ram = memoria_host_total_gb()
        for dev in sorted(Path("/sys/class/drm").glob("card*/device")):
            vendor = dev / "vendor"
            vram = dev / "mem_info_vram_total"
            if not (vendor.is_file() and vram.is_file()):
                continue
            try:
                if vendor.read_text(encoding="ascii", errors="replace").strip().lower() != "0x1002":
                    continue
                vram_gb = int(vram.read_text(encoding="ascii").strip()) / 2**30
                if vram_gb > 0:
                    return ram + vram_gb
            except (OSError, ValueError):
                continue
        return ram
    return sum(int(m["Capacity"]) for m in como_lista(powershell_json(
        "Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity"))) / 2**30


def memoria_cabe(exigencia: dict, gpu: float, fisica: float) -> bool:
    """Diz se a máquina atende a exigência de memória de um modelo.

    @param exigencia Bloco `memory` do modelo no catálogo.
    @param gpu Memória dedicada da GPU, em GB.
    @param fisica RAM física, em GB.
    @return bool Verdadeiro quando a divisão da GPU e a RAM física são pelo menos as exigidas.
    @llmdoc Arredonda as leituras para o GB inteiro: o Windows informa 64 GB como 63,9 em algumas máquinas.
    """
    return round(gpu) >= exigencia["gpu_dedicated_gb"] and round(fisica) >= exigencia["physical_ram_gb"]


def conferir_memoria(modelo_pedido: str | None) -> Resultado:
    """Confere a divisão da GPU e a RAM física contra a exigência dos modelos do catálogo.

    @param modelo_pedido Id do modelo escolhido em `--model`, ou None para conferir contra todos.
    @return Resultado Com modelo pedido: ok se cabe, falha se não cabe. Sem modelo pedido: ok listando os modelos que
            cabem, falha se nenhum cabe. Aviso no WSL2 quando o Windows não responde.
    @throws SystemExit Se o modelo pedido não existir no catálogo.
    @llmdoc A correção sugerida é a divisão da GPU que o modelo pede (Variable Graphics Memory / UMA frame buffer). No
            WSL2 os números são os do Windows, e a RAM da máquina virtual aparece à parte, com a dica do `.wslconfig`.
    """
    dica_wsl = ("Set [wsl2] memory=96GB in %USERPROFILE%\\.wslconfig and run 'wsl --shutdown' if you need larger "
                "host-side buffers (Engram / weight streaming).") if gpu_do_windows() else ""
    leituras = ler_memoria()
    if leituras is None:
        return Resultado("Memory", "warn", f"Windows did not report the GPU split to WSL2 (VM RAM "
                         f"{memoria_host_total_gb():.0f} GB)", dica_wsl)
    gpu, fisica = leituras
    leitura = f"GPU {gpu:.0f} GB of {fisica:.0f} GB"
    if dica_wsl:
        leitura += f" (WSL2 VM RAM {memoria_host_total_gb():.0f} GB)"
    modelos = carregar_catalogo()
    if modelo_pedido is not None:
        modelo = modelo_por_id(modelo_pedido)
        exigencia = modelo["memory"]
        if not memoria_cabe(exigencia, gpu, fisica):
            return Resultado("Memory", "fail", f"{leitura}; {modelo['name']} needs GPU {exigencia['gpu_dedicated_gb']} "
                             f"GB of {exigencia['physical_ram_gb']} GB",
                             f"Assign at least {exigencia['gpu_dedicated_gb']} GB to the GPU (Variable Graphics Memory "
                             f"/ UMA frame buffer) and reboot; {modelo['name']} needs {exigencia['physical_ram_gb']} GB "
                             "of RAM.")
        return Resultado("Memory", "ok", f"{leitura}; {modelo['name']} fits", dica_wsl)
    cabem = [m["name"] for m in modelos if memoria_cabe(m["memory"], gpu, fisica)]
    if not cabem:
        menor = min((m["memory"] for m in modelos), key=lambda e: e["gpu_dedicated_gb"])
        return Resultado("Memory", "fail", f"{leitura}; no model fits",
                         f"The smallest model needs GPU {menor['gpu_dedicated_gb']} GB of {menor['physical_ram_gb']} GB.")
    return Resultado("Memory", "ok", f"{leitura}; fits: {', '.join(cabem)}", dica_wsl)


def conferir_energia() -> Resultado:
    """Confere o plano de energia (Windows: High performance + G-Helper; Linux: cpufreq scaling_governor).

    @return Resultado Aviso fora do perfil de alto desempenho.
    @llmdoc No Linux lê `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` quando disponível.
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
    avisos = []
    if PLANO_ALTO_DESEMPENHO not in plano:
        avisos.append("power plan is not High performance")
    config = Path(os.environ.get("APPDATA", "")) / "GHelper" / "config.json"
    if config.exists():
        ajustes = json.loads(config.read_text(encoding="utf-8"))
        modo = ajustes.get("performance_mode")
        total = ajustes.get(f"limit_total_{modo}")
        if total != LIMITE_POTENCIA_W:
            avisos.append(f"G-Helper power limit is {total} W in mode {modo}")
        if ajustes.get(f"auto_boost_{modo}") not in (0, None):
            avisos.append("CPU boost is on")
        detalhe = f"G-Helper mode {modo}, {total} W"
    else:
        detalhe = "power limit not verified (G-Helper not found)"
    if avisos:
        return Resultado("Power", "warn", "; ".join(avisos),
                         f"Use the High performance plan, SPL/sPPT/fPPT at {LIMITE_POTENCIA_W} W and CPU boost off.")
    return Resultado("Power", "ok", f"High performance plan, {detalhe}")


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
    """Confere o disco livre na unidade dos pesos contra o modelo de produção do catálogo.

    @param pasta Raiz dos pesos.
    @return Resultado Aviso quando não cabe a pasta de pesos do modelo de produção ainda não baixado.
    @llmdoc O `pull` confere de novo, com o modelo escolhido. Com os pesos do modelo de produção já completos em
            `<pasta>\\<id>` (`pesos_prontos`), não há o que baixar e o disco não é aviso.
    """
    alvo = pasta
    while not alvo.exists() and alvo.parent != alvo:
        alvo = alvo.parent
    livre = shutil.disk_usage(alvo).free / 2**30
    rotulo_unidade = Path(alvo).anchor if eh_windows() else str(alvo)
    producao = next((m for m in carregar_catalogo() if m["status"] == "production"), None)
    if producao and pesos_prontos(pasta / producao["id"], producao):
        return Resultado("Disk", "ok", f"{livre:.0f} GB free on {rotulo_unidade} ({producao['name']} already "
                         "downloaded)")
    if producao and livre < producao["disk_gb"]:
        return Resultado("Disk", "warn", f"{livre:.0f} GB free on {rotulo_unidade}",
                         f"{producao['name']} needs about {producao['disk_gb']} GB of disk.")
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


def doctor(argumentos: argparse.Namespace) -> int:
    """Roda todas as conferências e imprime o resultado.

    @param argumentos Opções da linha de comando (`--weights-root` e `--model`).
    @return int 0 sem falha; 1 com alguma falha.
    @llmdoc Uma conferência que não consegue ler o sistema vira falha com a mensagem do erro, sem parar as demais.
            Sem `--model`, a memória é conferida contra todos os modelos do catálogo. Sem `--weights-root`,
            usa `pasta_pesos_raiz()` (`NAPKIN_WEIGHTS_DIR` > `dados/config.json` > `weights/`), com erro de
            `dados/config.json` reportado na conferência de disco sem abortar as demais.
    """
    conferencias = [conferir_windows, conferir_gpu, conferir_npu, lambda: conferir_memoria(argumentos.model),
                    conferir_energia, conferir_paginacao, lambda: _conferir_disco_configurado(argumentos.weights_root),
                    conferir_python_rocm, conferir_ferramentas_build]
    resultados = []
    for conferencia in conferencias:
        try:
            resultados.append(conferencia())
        except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError) as erro:
            nome = getattr(conferencia, "__name__", "check").replace("conferir_", "")
            resultados.append(Resultado(nome, "fail", f"could not check: {erro}"))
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
            Imprime o `api_id` de cada um, o id do modelo nas respostas do servidor HTTP.
    """
    modelos = carregar_catalogo()
    leituras = ler_memoria()
    raiz = argumentos.weights_root if argumentos.weights_root is not None else pasta_pesos_raiz()
    raiz.mkdir(parents=True, exist_ok=True)
    livre = shutil.disk_usage(raiz).free / 2**30
    memoria = (f"GPU memory: {leituras[0]:.0f} GB, RAM: {leituras[1]:.0f} GB" if leituras else
               "GPU memory: unknown (Windows did not answer WSL2; the memory requirement was not checked)")
    print(f"Weights root: {raiz}\n{memoria}, free disk: {livre:.0f} GB\n")
    cabem = []
    texto_baixados = {m["id"] for m in modelos if pesos_prontos(raiz / m["id"], m)}
    visao_pendentes = {m["id"] for m in modelos
                       if m["id"] in texto_baixados and _visao_pendente_no_pull(raiz / m["id"], m)}
    mtp_pendentes = {m["id"] for m in modelos
                     if m["id"] in texto_baixados and _mtp_pendente_no_pull(raiz / m["id"], m)}
    baixados = texto_baixados - visao_pendentes - mtp_pendentes
    for m in modelos:
        exigencia = m["memory"]
        baixado = m["id"] in baixados
        so_visao = m["id"] in visao_pendentes
        com_mtp = m["id"] in mtp_pendentes
        disco_preciso = DISCO_VISAO_GB if so_visao else (0 if baixado or com_mtp else m["disk_gb"])
        if (leituras is None or memoria_cabe(exigencia, *leituras)) and livre >= disco_preciso:
            situacao = ("fits (vision missing, MTP update available)" if so_visao and com_mtp
                        else "fits (vision missing)" if so_visao else "downloaded (MTP update available)" if com_mtp
                        else "downloaded" if baixado else "fits")
            cabem.append(m)
        else:
            situacao = "does not fit"
        print(f"  {m['id']:<20} {m['name']:<38} {m['status']:<13} {m['disk_gb']:>4} GB  {situacao}")
    cabem.sort(key=lambda m: (m["memory"]["gpu_dedicated_gb"], m["memory"]["physical_ram_gb"]), reverse=True)
    perguntar = not argumentos.yes
    if argumentos.model and argumentos.model != TODOS_MODELOS:
        escolhido = modelo_por_id(argumentos.model)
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
            escolhidos = escolher_modelos(cabem, baixados, visao_pendentes, mtp_pendentes)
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
    disco_total = sum(m["disk_gb"] for m in novos) + (DISCO_VISAO_GB if apenas_visao else 0) + max(0, len(apenas_visao) - 1) * TAMANHO_VISAO_GB
    if disco_total > livre:
        nomes_disco = ", ".join(m["id"] for m in novos + apenas_visao)
        raise SystemExit(f"{nomes_disco} need about {disco_total} GB free disk, found {livre:.1f} GB on {raiz}")
    if escolhidos:
        avisar_hf_token()
    falhas_mtp = [falha for escolhido in escolhidos if (falha := baixar_modelo(escolhido, raiz, perguntar))]
    from . import release
    for m in todos_escolhidos:
        if pesos_prontos(raiz / m["id"], m):
            print()
            release.garantir_pacote(m["id"], PASTA_KERNELS_PADRAO / m["id"], raiz / m["id"],
                                    PASTA_DADOS_DOWNLOADS / m["id"])
    _preparar_rocm(todos_escolhidos)
    for falha in falhas_mtp:
        print(f"\n{falha}", flush=True)
    return 1 if falhas_mtp else 0


def repositorio_huggingface(valor: str) -> str:
    """Valida o argumento de `napkin convert`, aceitando também o endereço da página do modelo.

    @param valor `<dono>/<nome>` ou `https://huggingface.co/<dono>/<nome>`.
    @return str `<dono>/<nome>`.
    @throws argparse.ArgumentTypeError Outra forma.
    @llmdoc O nome vira parte de uma URL e de uma pasta: `.` e `..` são recusados.
    """
    nome = valor.strip().removeprefix("https://huggingface.co/").rstrip("/")
    partes = nome.split("/")
    if len(partes) != 2 or any(not re.fullmatch(r"[A-Za-z0-9._-]+", p) or p in (".", "..") for p in partes):
        raise argparse.ArgumentTypeError(f"{valor!r} is not a Hugging Face model (<owner>/<model>)")
    return nome


def convert(argumentos: argparse.Namespace) -> int:
    """Converte um ajuste do Qwen4-35B-A3B do Hugging Face para o formato do motor.

    @param argumentos Opções (`repository`, `--revision`, `--output`, `--check-only`, `--yes`).
    @return int 0 com os pesos prontos, com `--check-only` ou com a confirmação recusada.
    @throws SystemExit Repositório inacessível, modelo que o motor não roda, disco insuficiente ou falha da conversão.
    @llmdoc O modelo base é o de `converter.mtp` no catálogo (o BF16 da Qwen, em revisão fixa). A conferência lê só
            JSONs e cabeçalhos. O motor é o do modelo do catálogo, e a torre de visão dele continua a do catálogo: a do
            ajuste fica na pasta do ajuste. Os pesos vão para `<raiz>/<dono>--<nome>`, que o `pull` não toca.
    """
    from . import pacote
    try:
        from .converters import conversor_ajuste_qwen4 as conversor
        from .converters.conversor_qwen4 import GIB, NOME_ESTADO, Fonte, tamanho_shard_saida
    except ModuleNotFoundError as erro:
        if erro.name == "numpy":
            raise SystemExit("numpy is required to convert a model (no PyTorch needed): "
                             "run installer/install.ps1 or 'pip install numpy'") from None
        raise
    from .converters.recibo_qwen4 import ler_ajuste
    modelo = next(m for m in carregar_catalogo() if (m.get("converter") or {}).get("type") == "qwen4_mxfp4_plefp8")
    base = modelo["converter"]["mtp"]
    repositorio = argumentos.repository
    destino = argumentos.output if argumentos.output is not None else pasta_pesos_raiz() / repositorio.replace("/", "--")
    if destino.resolve() == (pasta_pesos_raiz() / modelo["id"]).resolve():
        raise SystemExit(f"{destino} is the folder of 'napkin pull {modelo['id']}': choose another one with --output")
    avisar_hf_token()
    try:
        revisao = conversor.resolver_revisao(repositorio, argumentos.revision)
        print(f"Checking {repositorio} at {revisao[:12]} ...", flush=True)
        fonte = conversor.FonteComBase(Fonte(repositorio, revisao), Fonte(base["huggingface"], base["revision"]))
        plano, do_base, fora_do_indice = conversor.planejar_ajuste(fonte)
        baixar = sum(t.origem.bytes for s in plano.shards for t in s.tensores
                     if t.origem is not None and not t.transformacao.endswith("_escala"))
        baixar += sum(t.bytes for t in plano.descartados)
        gravar = sum(tamanho_shard_saida(s) for s in plano.shards) + sum(t.bytes for t in plano.descartados)
        print(f"It is a fine-tune of Qwen4-35B-A3B that the engine can run.\n"
              f"Download: {baixar / GIB:.0f} GiB. Converted weights: {gravar / GIB:.0f} GiB in {destino}")
        for parte in do_base:
            print(f"The repository has no {parte}: they come from {base['huggingface']}.")
        if fora_do_indice:
            print(f"Not used, because the index of the model does not list them: {', '.join(fora_do_indice)}")
        if argumentos.check_only:
            return 0
        pronto = ler_ajuste(destino)
        if (pronto is not None and (pronto["repositorio"], pronto["revisao"]) == (repositorio, revisao)
                and pesos_prontos(destino, modelo)
                and pacote.validar_shard_visao(destino / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO)[0]):
            print("Already converted.")
        else:
            if not argumentos.yes and input(f"Download and convert {repositorio}? [y/N] ").strip().lower() != "y":
                return 0
            conversor.converter_ajuste(fonte, plano, do_base, destino,
                                       pasta_visao=destino / pacote.SUBPASTA_VISAO_PESOS)
    except urllib.error.HTTPError as erro:
        if erro.code in (401, 403, 404):
            raise SystemExit(f"Hugging Face denied access to {repositorio} (HTTP {erro.code}): check the name and "
                             "--revision, and set HF_TOKEN if the model is private or gated") from None
        raise SystemExit(f"download failed for {repositorio} (HTTP {erro.code}): {erro.reason}") from None
    except (RuntimeError, ValueError, OSError) as erro:
        mensagem = str(erro)
        if "conflicting conversion state" in mensagem:
            mensagem += f"; choose another folder with --output, or remove {destino / NOME_ESTADO} to start again"
        raise SystemExit(f"cannot convert {repositorio}: {mensagem}") from None
    conferir_pesos(destino, f"run 'napkin convert {repositorio}' again to resume the download")
    from . import release
    pasta_motor = PASTA_KERNELS_PADRAO / modelo["id"]
    print()
    release.garantir_pacote(modelo["id"], pasta_motor, pasta_pesos_raiz() / modelo["id"],
                            PASTA_DADOS_DOWNLOADS / modelo["id"])
    _preparar_rocm([modelo])
    print(f"\nWeights ready in {destino}\nStart the engine with: "
          f"{_formatar_comando(['napkin', 'resident', '--fast', '--weights', str(destino)])}")
    return 0


def _preparar_rocm(modelos: list[dict]) -> None:
    """Confere o ROCm no Linux, ou instala no Windows o que os motores baixados precisam.

    @param modelos Entradas do catálogo com o motor instalado.
    @return None
    @throws SystemExit Os de `garantir_para_motor`.
    @llmdoc Último passo do `pull` e do `convert`. No Linux só avisa: o ROCm é do sistema.
    """
    if not eh_windows():
        from .requisitos_linux import situacao_rocm
        estado, mensagem, correcao = situacao_rocm()
        if estado != "ok":
            print(f"\nBefore loading the model: {mensagem}. {correcao}", flush=True)
    else:
        from .rocm import garantir_para_motor
        for m in modelos:
            garantir_para_motor(PASTA_KERNELS_PADRAO / m["id"] / NOME_EXECUTAVEL_RESIDENTE)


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
          f"read token at https://huggingface.co/settings/tokens and set it before 'napkin pull':\n{passos}", flush=True)


def escolher_modelos(cabem: list[dict], baixados: set[str], visao_pendentes: set[str],
                     mtp_pendentes: set[str]) -> list[dict]:
    """Pergunta à pessoa quais modelos baixar.

    @param cabem Modelos que cabem, do maior para o menor; o primeiro é o recomendado.
    @param baixados Ids dos modelos já baixados e completos.
    @param visao_pendentes Ids cujo texto já está completo e falta apenas a torre de visão (~1 GB).
    @param mtp_pendentes Ids cujo texto já está completo e há um MTP mais novo para baixar.
    @return list[dict] Modelos escolhidos, na ordem do menu; lista vazia quando a pessoa cancela.
    @throws SystemExit Se a resposta não for uma das opções do menu.
    @llmdoc Enter escolhe o recomendado; um número escolhe aquele modelo; `a` escolhe todos os do menu; `q` cancela.
            Modelo já baixado aparece marcado e não soma no total de `a`.
    """
    def tamanho(m: dict) -> float:
        """GB que faltam baixar do modelo, ou o tamanho dele quando já está completo."""
        if m["id"] not in visao_pendentes | mtp_pendentes:
            return m["disk_gb"]
        return ((TAMANHO_VISAO_GB if m["id"] in visao_pendentes else 0)
                + (m["converter"]["mtp"]["size_gb"] if m["id"] in mtp_pendentes else 0))

    print("\nWhich model do you want to download?")
    for numero, m in enumerate(cabem, start=1):
        notas = [n for n, sim in (("recommended", numero == 1), ("already downloaded", m["id"] in baixados),
                                  ("vision tower missing", m["id"] in visao_pendentes),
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


def baixar_modelo(escolhido: dict, raiz: Path, perguntar: bool) -> str | None:
    """Baixa (e converte, quando o catálogo pede) um modelo para `<raiz>/<id>` e confere a pasta.

    @param escolhido Entrada do catálogo.
    @param raiz Raiz dos pesos.
    @param perguntar Verdadeiro para pedir confirmação [y/N] antes de baixar.
    @return str | None Mensagem da troca do MTP que falhou, ou None. Não é erro fatal: o motor funciona com o MTP anterior.
    @throws SystemExit Conversor desconhecido, falha de conversão/download ou pasta
            baixada que não passa em `conferir_pesos` (ou torre de visão inválida quando exigida pelo molde).
    @llmdoc Modelos já no formato do motor usam `huggingface_hub.snapshot_download`; modelos com bloco `converter`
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
    texto_pronto = conversor is not None and pesos_prontos(destino, escolhido)
    so_visao = texto_pronto and extrair_visao and not pacote.validar_shard_visao(shard_visao)[0]
    troca_mtp = texto_pronto and _mtp_pendente_no_pull(destino, escolhido)
    so_mtp = troca_mtp and not so_visao
    if conversor is not None:
        tipo_conv = conversor.get("type") if isinstance(conversor, dict) else None
        if tipo_conv != "qwen4_mxfp4_plefp8":
            raise SystemExit(f"{escolhido['id']}: unsupported converter type {tipo_conv!r} in {CATALOGO}")
        resumo_conv = conversor.get("summary") or "Streaming conversion to engine format (NumPy only, no PyTorch)."
        if so_visao:
            print("Vision tower: streaming 333 BF16 visual tensors (~852 MiB) without re-downloading text weights.")
        if troca_mtp:
            print(f"MTP update: only the MTP weights of {conversor['mtp']['huggingface']} are downloaded "
                  f"({conversor['mtp']['size_gb']} GB). More drafted tokens are accepted; the answers do not change.")
        if not texto_pronto:
            print(f"Conversion: {resumo_conv}")
    if so_visao:
        mais_mtp = f" and the new MTP weights ({conversor['mtp']['size_gb']} GB)" if troca_mtp else ""
        prompt_confirmacao = f"Download vision tower for {escolhido['huggingface']} (~0.9 GB){mais_mtp}? [y/N] "
    elif so_mtp:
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
            if so_visao:
                conversor_qwen4.extrair_torre_visao_qwen4(
                    destino_visao,
                    repositorio=escolhido["huggingface"],
                    revisao=conversor["revision"],
                )
            elif not so_mtp:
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
            operacao = "vision tower extraction" if so_visao else "conversion"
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
        snapshot_download(repo_id=escolhido["huggingface"], local_dir=destino)
    conferir_pesos(destino, f"run 'napkin pull {escolhido['id']}' again to resume the download")
    if extrair_visao:
        ok_visao, motivo_visao = pacote.validar_shard_visao(shard_visao)
        if not ok_visao:
            raise SystemExit(
                f"vision tower {shard_visao} is incomplete ({motivo_visao}): "
                f"run 'napkin pull {escolhido['id']}' again"
            )
    proximo = (f"napkin resident --model {escolhido['id']}" if raiz.resolve() == pasta_pesos_raiz().resolve()
               else f"napkin resident --weights {destino}")
    print(f"Weights ready in {destino}\nStart the engine with: {proximo}")
    return falha_mtp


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
    medico.set_defaults(funcao=doctor)
    cfg_cmd = sub.add_parser("config", allow_abbrev=False,
                             help="print the weights folder in use and its source, or set it in dados/config.json "
                             "(ignored by git pull)")
    cfg_cmd.add_argument("--weights-dir", dest="weights_dir", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                         metavar="DIR", help="set the default weights root folder in dados/config.json")
    cfg_cmd.add_argument("--reset", action="store_true", help="remove weights_dir from dados/config.json (back to weights/)")
    cfg_cmd.set_defaults(funcao=config)
    puxar = sub.add_parser("pull", allow_abbrev=False, help="choose and download a model")
    puxar.add_argument("model", nargs="?", help=f"model id from models/catalog.json, or '{TODOS_MODELOS}' for every "
                       "model that fits (without it, a menu lets you choose)")
    puxar.add_argument("--weights-root", type=Path, default=None,
                       help="download into <folder>\\<model id> "
                       "(default: NAPKIN_WEIGHTS_DIR, dados/config.json weights_dir, or weights/)")
    puxar.add_argument("--yes", action="store_true", help="download without asking")
    puxar.add_argument("--recommend-only", action="store_true", help="print the recommendation and stop")
    puxar.set_defaults(funcao=pull)
    converter = sub.add_parser("convert", allow_abbrev=False,
                               help="convert a fine-tune of Qwen4-35B-A3B from Hugging Face to the engine format")
    converter.add_argument("repository", type=repositorio_huggingface, metavar="OWNER/MODEL",
                           help="Hugging Face model with BF16 safetensors")
    converter.add_argument("--revision", action=OpcaoUnica, type=texto_nao_vazio, default="main", metavar="REV",
                           help="branch, tag or commit (default: main)")
    converter.add_argument("--output", action=OpcaoUnica, type=Path, default=None, metavar="DIR",
                           help="folder for the converted weights (default: <weights root>\\<owner>--<model>)")
    converter.add_argument("--check-only", action="store_true",
                           help="say if the engine can run the model, without downloading the weights")
    converter.add_argument("--yes", action="store_true", help="convert without asking")
    converter.set_defaults(funcao=convert)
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
    servir.add_argument("--yarn", dest="yarn", action="store_true", default=False,
                        help="with --model: opt-in YaRN RoPE scaling for contexts above native max_position_embeddings "
                        "(e.g. 524288 on Qwen3.8-Flash-Next; not needed on Qwen4-35B-A3B which is 1M native)")
    servir.add_argument("--no-memory-check", dest="no_memory_check", action="store_true",
                        help="with --model, package authors: serve a slots x context the template has not measured "
                        "yet (the engine fails at start if it does not fit)")
    servir.add_argument("--no-npu", dest="no_npu", action="store_true", default=False,
                        help="with --model: disable NPU prefill offloading and run 100%% on GPU (GPU_declarada route; "
                        "also selected automatically with a warning when the NPU/XRT driver is unavailable)")
    servir.add_argument("--dry-run", action="store_true", help="print the server command line and stop")
    servir.set_defaults(funcao=serve)
    return parser


def principal() -> int:
    """Executa o subcomando pedido.

    @return int Código de saída.
    @llmdoc Ponto de entrada do comando `napkin` e de `python -m napkin`.
    """
    argumentos = montar_argumentos().parse_args()
    return argumentos.funcao(argumentos)


if __name__ == "__main__":
    sys.exit(principal())
