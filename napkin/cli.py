"""NAPKIN command line: check the machine, download models, install the engine build, run the resident and serve.

Responsabilidades:
- `doctor`: conferir Windows, GPU e driver, NPU e driver, memória (a divisão da GPU e a RAM física contra a
  exigência de cada modelo do catálogo, ou do modelo pedido em `--model`), energia, arquivo de paginação, disco,
  Python e ROCm SDK e as ferramentas do `build` (só aviso), dizendo o que ajustar em cada item fora do esperado;
- `pull`: ler `models/catalog.json`, cruzar a exigência de memória medida de cada modelo com a memória da GPU,
  a RAM física e o disco livre, propor o maior modelo que cabe e baixar os pesos do Hugging Face com retomada para
  `weights/<id>`, já no formato que o motor carrega (`--recommend-only` só mostra a tabela e a recomendação, para o
  instalador); modelos com bloco `converter` (ex.: `qwen4-35b-a3b`) são convertidos em streaming na hora do download
  sem PyTorch (`conversor_qwen4.py`, só NumPy), extraindo também a torre de visão em `weights/<id>/vision` quando o
  molde `models/engines/<id>.json` declara `visao`;
- `build`: compilar o motor de um modelo no Windows e instalar a saída em `kernels/<id>` (módulo `build`);
- `package`: instalar em `kernels/<id>` o pacote do motor (programas, NPU, seleção do draft, DFlash2 e torre de visão)
  a partir de uma pasta de origem, conferido contra o molde `models/engines/<id>.json` (módulo `pacote`);
- `resident`: achar sozinho o modelo, a pasta de pesos (`weights/<id>`) e a pasta do build (`kernels/<id>`), conferir
  que estão completas, subir o residente dos pesos (módulo `residente`) com `manter_vivo` e Delta-E8M0, gravar o
  registro da carga em `dados/residente/compartilhado.json` e deixá-lo em segundo plano (`--stop` descarrega,
  `--foreground` mantém até o Ctrl+C), com `--weights` e `--kernels` só para sobrescrever;
- `serve --model`: montar a configuração do motor real a partir do registro do residente vivo, do molde e do
  catálogo (`dados/motor`), com o modo lido do residente e as vagas de `--slots`;
- `resident` e `serve`: traduzir as opções públicas em inglês para o argv interno do residente dos pesos e do
  servidor HTTP pelas tabelas `TRADUCOES_RESIDENTE` e `TRADUCOES_SERVIDOR`, e executar o processo (ou só mostrar o
  argv com `--dry-run`).

@package napkin
@llmdoc Roda no Python do Windows (3.12). Lê o sistema por PowerShell/CIM, sem alterar nada; as versões de driver
        conferidas são as mínimas testadas num Ryzen AI Max+ 395 com 128 GB. Textos para a pessoa e opções da CLI em
        inglês; identificadores em português. A CLI pública aceita só as opções declaradas: grafia interna,
        abreviação, opção repetida ou desconhecida falham no argparse (código 2). Pasta padrão sem pesos ou sem o
        build nunca vira valor padrão silencioso: falha dizendo onde procurou e qual opção passar.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

RAIZ = Path(__file__).resolve().parent.parent
"""Pasta do NAPKIN (onde o repositório foi clonado)."""

CATALOGO = RAIZ / "models" / "catalog.json"
"""Catálogo de modelos suportados."""

PASTA_PESOS_PADRAO = RAIZ / "weights"
"""Raiz padrão dos pesos (fora do Git): o `pull` grava cada modelo em `weights/<id>` e o `resident` procura lá."""

PASTA_KERNELS_PADRAO = RAIZ / "kernels"
"""Raiz das fontes do motor e dos builds (`kernels/<id>`, fora do Git): o `build` grava cada modelo em `kernels/<id>`
e o `resident` procura lá. O build é por modelo (objeto de código, DLL e residente compilados com as dimensões dele),
por isso os três ficam juntos na pasta do modelo."""

NOME_EXECUTAVEL_RESIDENTE = "napkin-resident.exe"
"""Nome público do residente dos pesos dentro de `kernels/<id>`; o compilador gera `residente_pesos.exe`."""

NOME_CODIGO_GPU = "napkin.hsaco"
"""Nome público do objeto de código da GPU dentro de `kernels/<id>`; o compilador gera `persistente.hsaco`."""

PASTA_DADOS_RESIDENTE = RAIZ / "dados" / "residente"
"""Pasta do registro da carga (`compartilhado.json`) e dos logs de `napkin resident` (fora do Git)."""

NOME_DLL_MOTOR = "napkin-engine.dll"
"""Nome público da DLL do motor dentro de `kernels/<id>`; o compilador gera `mk395_motor.dll`."""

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

VERSAO_ROCM = "10.2.0"
"""Versão das wheels do ROCm SDK com que o motor é compilado e testado."""

CHAVE_CLASSE_VIDEO = r"HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000"
"""Chave do registro com `HardwareInformation.qwMemorySize` do primeiro adaptador de vídeo."""


TODOS_MODELOS = "all"
"""Argumento de `napkin pull` que baixa todos os modelos que cabem e os ainda sem medição."""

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
    @llmdoc O residente grava `pesos=` e `hsaco=` na assinatura da carga como escritos, e o servidor exige o mesmo
            texto no argv do motor; por isso nada aqui resolve nem normaliza o caminho.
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
            interno quando dada, e o padrão do próprio motor vale. `grupo` reúne opções exclusivas entre si, com
            uma delas obrigatória.
    """

    publica: str
    destino: str
    interna: tuple[str, ...]
    ajuda: str
    tipo: Callable[[str], object] | None = None
    obrigatoria: bool = False
    padrao: object = None
    escolhas: tuple | None = None
    metavar: str | None = None
    grupo: str | None = None


TRADUCOES_RESIDENTE = (
    Traducao("--control", "controle", ("controle={}",), "control pipe name, \\\\.\\pipe\\<NAME> (default: a random "
             "napkin-<hex> name, recorded in the registry)", texto_nao_vazio, metavar="NAME"),
    Traducao("--headers", "cabecalhos", ("cabecalhos={}",), "folder with the safetensors headers (engine default: "
             "the weights folder)", texto_nao_vazio, metavar="DIR"),
    Traducao("--model-config", "config", ("config={}",), "model config.json (engine default: <weights>/config.json)",
             texto_nao_vazio, metavar="FILE"),
    Traducao("--context", "contexto", ("contexto={}",), "context the weight load is declared for (default: the "
             "model's maximum context from models/catalog.json); the engine allocates the KV cache, and the server "
             "refuses an engine config whose context differs from it with one slot or exceeds it in the batch",
             inteiro_positivo, metavar="N"),
    Traducao("--batch", "lote", ("lote={}",), "simultaneous requests the weight plan is sized for (engine default "
             "when omitted)", inteiro_positivo, metavar="N"),
    Traducao("--tokens-per-step", "m", ("m={}",), "tokens per request per step, the MTP width (engine default when "
             "omitted)", inteiro_positivo, metavar="N"),
)
"""Opções públicas de `napkin resident` → chaves `chave=valor` do residente (`ler_opcoes` de residente_pesos.hip).

`pesos=` e `hsaco=` não estão na tabela: saem de `resolver_pesos` e `resolver_kernels` (`--model`, `--weights`,
`--kernels`). O `contexto=` sem `--context` recebe o `context_max` do modelo e o `controle=` sem `--control` recebe um
nome aleatório em `argv_residente`, que também liga por padrão `manter_vivo=1` e `mxfp4_delta_e8m0=1` (desligáveis
por `--no-keep-alive` e `--no-delta-e8m0`). As opções de diagnóstico do residente (`rastrear_hip`, `fio_motor`) não
têm forma pública."""

TRADUCOES_SERVIDOR = (
    Traducao("--host", "endereco", ("--endereco", "{}"), "listen address (default: 127.0.0.1)",
             texto_nao_vazio, padrao="127.0.0.1", metavar="ADDRESS"),
    Traducao("--port", "porta", ("--porta", "{}"), "TCP port (default: 8080)", porta_tcp, padrao=8080, metavar="PORT"),
    Traducao("--model", "modelo_servido", (), "model id: serve the real engine on the running resident (napkin "
             "resident), with the engine package in kernels\\<model id>; the mode (normal or fast) comes from the "
             "resident. Default: the model of the running resident; with no resident, a menu of the downloaded "
             "models and the mode, which then loads the chosen one; the menu also asks the slots (only those that "
             "fit) and the KV cache unless --slots, --context or --kv-cache is given. The web chat can then switch "
             "model, mode and profile live (the server restarts in this console)", texto_nao_vazio,
             metavar="ID", grupo="motor"),
    Traducao("--engine-config", "motor_configuracao", ("--motor", "real", "--motor-configuracao", "{}"),
             "engine config JSON (resident registry, engine DLL, slot profiles): serve the real engine; a relative "
             "path is resolved from the current folder", caminho_absoluto, metavar="FILE", grupo="motor"),
    Traducao("--simulated", "motor_simulado", ("--motor", "simulado"), "serve the simulated engine (no GPU), for "
             "client tests", grupo="motor"),
    Traducao("--slots", "vagas", ("--vagas", "{}"), "concurrent request slots: 1, 2 or 4 (default: from the engine "
             "config; with --model, the model's default; with no --model, the menu asks)", int, escolhas=(1, 2, 4), metavar="{1,2,4}"),
    Traducao("--metrics-db", "banco", ("--banco", "{}"), "SQLite file for the metrics; a relative path is resolved "
             "from the current folder (default: inside the server folder of the package)", caminho_absoluto,
             metavar="FILE"),
    Traducao("--quiet", "silencioso", ("--silencioso",), "turn the access log off"),
)
"""Opções públicas de `napkin serve` → opções do `python -m napkin.server` (`ler_argumentos` do `__main__`)."""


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
    @param traducoes Tabela (`TRADUCOES_RESIDENTE` ou `TRADUCOES_SERVIDOR`).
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
            extras = {} if t.grupo is not None else {"required": t.obrigatoria}
            alvo.add_argument(t.publica, dest=t.destino, action=OpcaoUnica, type=t.tipo, default=t.padrao,
                              choices=t.escolhas, metavar=t.metavar, help=t.ajuda, **extras)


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
            shards truncados ou pastas geradas só com cabeçalhos (`conversor_qwen4.py headers`).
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


def conferir_pesos(pasta: Path, como_corrigir: str) -> dict:
    """Confere uma pasta de pesos e diz de que modelo ela é.

    @param pasta Pasta do checkpoint que o motor carrega.
    @param como_corrigir Frase com a correção para pasta ou `config.json` ausente.
    @return dict Entrada do catálogo do modelo dos pesos (pelo `model_type` do `config.json`).
    @throws SystemExit Pasta ausente; `config.json` ou índice ausente ou ilegível; `model_type` fora do catálogo;
            checkpoint que não é Quark ou não está no formato do motor (sem os `TENSORES_FORMATO_MOTOR`); arquivo de
            peso citado no índice e ausente na pasta.
    @llmdoc Espelha a detecção que o motor faz antes de carregar (quantização Quark e os tensores do formato), para a
            pessoa receber o motivo em inglês antes de o residente subir. Não lê os pesos: só os dois JSON e a
            existência dos shards, então roda em segundos mesmo com 123 GB.
    """
    if not pasta.is_dir():
        raise SystemExit(f"weights folder {pasta} not found: {como_corrigir}")
    config = ler_json_pesos(pasta / "config.json", como_corrigir)
    modelos = carregar_catalogo()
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
        motivo = modelo.get("conversion") or baixar
        raise SystemExit(f"{pasta} is not in the engine format (the index lacks {', '.join(faltam_tensores)}): "
                         f"{motivo}")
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
    """Escolhe um dos modelos baixados em `weights\\<id>` quando o comando veio sem `--model`.

    @return dict Entrada do catálogo do modelo escolhido.
    @throws SystemExit Nenhum modelo baixado; vários modelos sem terminal interativo para perguntar; resposta que não
            é um número da lista.
    @llmdoc Com um modelo só, ele é o escolhido, sem pergunta. Com vários, mostra a lista numerada na ordem do
            catálogo e pergunta, com Enter escolhendo o primeiro. Sem terminal interativo (entrada redirecionada),
            não adivinha: falha listando os ids para o `--model`.
    """
    baixados = [m for m in carregar_catalogo() if (PASTA_PESOS_PADRAO / m["id"]).is_dir()]
    if not baixados:
        raise SystemExit(f"no downloaded model found in {PASTA_PESOS_PADRAO}: download one with 'napkin pull', "
                         "or pass the weights folder with --weights <folder>")
    if len(baixados) == 1:
        return baixados[0]
    if not sys.stdin.isatty():
        raise SystemExit(f"several models found in {PASTA_PESOS_PADRAO} "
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
        pasta = PASTA_PESOS_PADRAO / pedido["id"]
        modelo = conferir_pesos(pasta, f"download the model with 'napkin pull {pedido['id']}', or pass the weights "
                                       "folder with --weights <folder>")
        pasta_texto = str(pasta)
    if pedido is not None and modelo["id"] != pedido["id"]:
        raise SystemExit(f"--model {pedido['id']} does not match the weights in {pasta_texto}, which are "
                         f"{modelo['id']}")
    return modelo, pasta_texto


def resolver_kernels(modelo: dict, kernels_dados: str | None) -> tuple[str, str]:
    """Acha o residente e o objeto de código da GPU do build de um modelo.

    @param modelo Entrada do catálogo.
    @param kernels_dados Texto de `--kernels`, ou None para `kernels/<id>`.
    @return tuple[str, str] Caminho do `napkin-resident.exe` e do `napkin.hsaco`.
    @throws SystemExit Se algum dos dois faltar, com a pasta procurada e as duas formas de corrigir.
    @llmdoc O caminho do objeto de código é montado por `os.path.join` sobre o texto dado, sem normalizar: o residente
            o grava como escrito e recusa o motor cujo argv traga outro texto.
    """
    pasta = kernels_dados if kernels_dados is not None else str(PASTA_KERNELS_PADRAO / modelo["id"])
    executavel = os.path.join(pasta, NOME_EXECUTAVEL_RESIDENTE)
    codigo = os.path.join(pasta, NOME_CODIGO_GPU)
    faltam = [os.path.basename(c) for c in (executavel, codigo) if not os.path.isfile(c)]
    if faltam:
        raise SystemExit(f"engine build for {modelo['id']} not found in {pasta} (missing {', '.join(faltam)}): install "
                         f"it with 'napkin pull {modelo['id']}', or pass the folder with --kernels <folder>")
    return executavel, codigo


def argv_residente(argumentos: argparse.Namespace) -> tuple[list[str], dict, int]:
    """Monta o argv interno do residente dos pesos.

    @param argumentos Opções de `napkin resident`.
    @return tuple[list[str], dict, int] Argv (`napkin-resident.exe` do build do modelo seguido das chaves
            `chave=valor`), a entrada do catálogo do modelo e o modo `gdn_mxfp4` pedido (0 sem `--fast`).
    @throws SystemExit Pelas resoluções de pesos e de build, quando algo falta ou `--fast` não tem `fast_mode` no catálogo.
    @llmdoc `pesos=` e `hsaco=` vêm primeiro, depois as opções da tabela; sem `--context`, o contexto é o
            `context_max` do modelo no catálogo, e sem `--control` o pipe recebe um nome `napkin-<hex>` aleatório.
            `manter_vivo=1` (o servidor só se anexa a um residente que fica vivo) e `mxfp4_delta_e8m0=1` (o que o
            catálogo mede nos dois modos) entram por padrão, salvo `--no-keep-alive` e `--no-delta-e8m0`. Com `--fast`,
            adiciona `gdn_mxfp4=<fast_mode>` conforme o modo validado do modelo em `models/catalog.json` (6 para
            Flash-Next, 3 para Qwen4-35B-A3B).
    """
    modelo, pesos = resolver_pesos(argumentos.model, argumentos.weights)
    executavel, codigo = resolver_kernels(modelo, argumentos.kernels)
    if argumentos.contexto is None:
        argumentos.contexto = modelo["context_max"]
    if argumentos.controle is None:
        argumentos.controle = f"napkin-{secrets.token_hex(16)}"
    opcoes = traduzir_opcoes(TRADUCOES_RESIDENTE, argumentos)
    if not argumentos.no_keep_alive:
        opcoes.append("manter_vivo=1")
    if not argumentos.no_delta_e8m0:
        opcoes.append("mxfp4_delta_e8m0=1")
    modo_gdn = 0
    if argumentos.fast:
        modo_fast = modelo.get("fast_mode")
        if not isinstance(modo_fast, int) or isinstance(modo_fast, bool) or modo_fast not in (1, 2, 3, 4, 5, 6):
            raise SystemExit(f"--fast is not configured for {modelo['id']} in {CATALOGO}")
        opcoes.append(f"gdn_mxfp4={modo_fast}")
        modo_gdn = modo_fast
    return [executavel, f"pesos={pesos}", f"hsaco={codigo}", *opcoes], modelo, modo_gdn


def argv_servidor(argumentos: argparse.Namespace) -> list[str]:
    """Monta o argv interno do servidor HTTP.

    @param argumentos Opções de `napkin serve`.
    @return list[str] Este Python com `-m napkin.server` e as opções internas.
    @llmdoc Roda com o diretório de trabalho em `PASTA_SERVIDOR`, onde o pacote público põe o módulo.
    """
    return [sys.executable, "-m", MODULO_SERVIDOR, *traduzir_opcoes(TRADUCOES_SERVIDOR, argumentos)]


def executar_ou_mostrar(argv: list[str], exigido: Path, ausente: str, diretorio: Path | None,
                        mostrar: bool, ambiente: dict[str, str] | None = None) -> int:
    """Mostra o argv interno ou executa o processo.

    @param argv argv interno.
    @param exigido Arquivo que precisa existir para executar.
    @param ausente Mensagem quando `exigido` falta.
    @param diretorio Diretório de trabalho do processo, ou None para o atual.
    @param mostrar Verdadeiro com `--dry-run`: imprime a linha de comando do Windows e não executa nada.
    @param ambiente Ambiente do processo, ou None para herdar o desta CLI.
    @return int 0 no `--dry-run`; senão o código de saída do processo.
    @throws SystemExit Se `exigido` não existir (só fora do `--dry-run`).
    @llmdoc A linha impressa usa as regras de aspas do Windows (`subprocess.list2cmdline`). A espera é a de
            `esperar_processo`, que não mata o filho no primeiro Ctrl+C.
    """
    if mostrar:
        print(subprocess.list2cmdline(argv))
        return 0
    if not exigido.is_file():
        raise SystemExit(f"{exigido} not found: {ausente}")
    return esperar_processo(subprocess.Popen(argv, cwd=diretorio, env=ambiente))


def esperar_processo(processo: subprocess.Popen) -> int:
    """Espera o processo filho sair, deixando-o encerrar sozinho no Ctrl+C.

    @param processo Processo já iniciado.
    @return int Código de saída do processo.
    @throws OSError Se o `kill` do segundo Ctrl+C falhar. O primeiro Ctrl+C só avisa e continua esperando; o
            segundo encerra o filho à força e espera a saída dele; nenhum KeyboardInterrupt sai daqui.
    @llmdoc O Ctrl+C do console chega também ao filho (mesmo grupo de console), que roda o próprio encerramento
            (o `finally` do servidor fecha a troca com o residente e grava as métricas). O `subprocess.run` mataria o
            filho 0,25 s depois. O Ctrl+Break é tratado como o Ctrl+C (sem isso, ele mataria esta CLI na hora).
    """
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    interrupcoes = 0
    while True:
        try:
            return processo.wait()
        except KeyboardInterrupt:
            interrupcoes += 1
            if interrupcoes == 1:
                print("napkin: waiting for the process to shut down (press Ctrl+C again to force it)",
                      file=sys.stderr, flush=True)
            else:
                processo.kill()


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
        print(subprocess.list2cmdline(argv))
        return 0
    motor_dll = os.path.join(os.path.dirname(argv[0]), NOME_DLL_MOTOR)
    return modulo_residente.rodar_residente(argv, modelo=modelo, pasta_dados=PASTA_DADOS_RESIDENTE,
                                            motor_dll=motor_dll, delta_e8m0=not argumentos.no_delta_e8m0,
                                            gdn_mxfp4=modo_gdn, primeiro_plano=argumentos.foreground)


def configuracao_do_modelo(modelo_id: str, vagas_pedidas: int | None, contexto_pedido: int | None,
                           conferir_memoria: bool, kv_cache: str = "bf16") -> tuple[Path, int]:
    """Monta a configuração do motor real de `serve --model` para o residente vivo.

    @param modelo_id Id do catálogo.
    @param vagas_pedidas `--slots`, ou None para as vagas padrão do molde.
    @param contexto_pedido `--context`, ou None para o maior contexto que cabe com essas vagas.
    @param conferir_memoria Falso com `--no-memory-check` (quem mede uma combinação nova).
    @param kv_cache Formato do KV cache QSA (`"bf16"` padrão δ=0 ou `"fp8"` opt-in OCP FP8 E4M3FN).
    @return tuple[Path, int] A configuração gerada em `dados/motor` e as vagas.
    @throws SystemExit Modelo sem molde ou com o pacote incompleto, sem residente vivo, residente de outro modelo, sem
            `manter_vivo` ou Delta-E8M0, com um modo `gdn_mxfp4` que não é o normal nem o `fast_mode` do catálogo, ou
            combinação (vagas, contexto) sem programas ou que não cabe na memória (`pacote.escolher_combinacao`).
    @llmdoc O modo sai do `estado` gravado no registro pelo `resident` (`gdn_mxfp4_modo`): 0 = normal, o `fast_mode`
            do catálogo = fast. O residente vivo é conferido pelo PID e pela criação (`residente_registrado_vivo`). A
            memória livre da GPU é a do `estado.pronto.livre_GPU` do registro (o residente logo depois da carga). Sem
            a conferência, a combinação ainda precisa existir nos programas, e o contexto padrão é o maior delas.
    """
    from . import pacote
    from . import residente as modulo_residente
    modelo = modelo_por_id(modelo_id)
    molde = pacote.carregar_molde(modelo["id"])
    pasta_pacote = PASTA_KERNELS_PADRAO / modelo["id"]
    faltas = pacote.conferir_pacote(molde, pasta_pacote)
    if faltas:
        raise SystemExit(f"the engine of {modelo['id']} is incomplete in {pasta_pacote} ({len(faltas)} missing, e.g. "
                         f"{faltas[0]}): install it with 'napkin pull {modelo['id']}'")
    registro = PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modulo_residente.residente_registrado_vivo(registro) is None:
        raise SystemExit(f"no resident is running: load the weights first with 'napkin resident --model "
                         f"{modelo['id']}' (add --fast for the fast mode)")
    dados = json.loads(registro.read_text(encoding="utf-8"))
    if dados.get("modelo") != modelo["id"]:
        raise SystemExit(f"the running resident holds {dados.get('modelo')}, not {modelo['id']}: unload it with "
                         f"'napkin resident --stop' and load {modelo['id']}")
    estado = dados.get("estado") or {}
    if not estado.get("manter_vivo") or not estado.get("mxfp4_delta_e8m0"):
        raise SystemExit("the running resident was started with --no-keep-alive or --no-delta-e8m0, which the server "
                         "cannot use: restart it with 'napkin resident --stop' and 'napkin resident' without them")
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
    if conferir_memoria:
        livre_gpu = (estado.get("pronto") or {}).get("livre_GPU")
        if not isinstance(livre_gpu, int):
            raise SystemExit(f"the registry {registro} has no free GPU memory (estado.pronto.livre_GPU): restart the "
                             "resident with this version")
        vagas, contexto = pacote.escolher_combinacao(molde, vagas_pedidas, contexto_pedido, livre_gpu,
                                                     pacote.memoria_host_livre())
    else:
        vagas = vagas_pedidas if vagas_pedidas is not None else molde["vagas_padrao"]
        candidatas = [c for v, c in pacote.combinacoes(molde)
                      if v == vagas and (contexto_pedido is None or c == contexto_pedido)]
        if not candidatas:
            raise SystemExit(f"{modelo['id']} has no engine programs for {vagas} slot(s)"
                             f"{f' of {contexto_pedido} tokens' if contexto_pedido else ''}")
        contexto = candidatas[0]
    configuracao = pacote.montar_configuracao(molde, registro, dados, vagas, contexto, pasta_pacote,
                                              PASTA_DADOS_MOTOR, gdn, modo, kv_cache=kv_cache)
    etiqueta_kv = ", FP8 KV cache" if kv_cache == "fp8" else ""
    print(f"Serving {modelo['name']} ({modo} mode{etiqueta_kv}, {vagas} slot{'s' if vagas > 1 else ''} of "
          f"{contexto:,} tokens) with {configuracao}", flush=True)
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
    pasta_pesos = argumentos.weights if argumentos.weights is not None else PASTA_PESOS_PADRAO / modelo["id"]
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
    livre_host = pacote.memoria_host_livre()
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


def perguntar_kv_cache() -> str:
    """Pergunta o formato do KV cache do `serve` sem `--model`.

    @return str "bf16" (Enter) ou "fp8".
    @throws SystemExit Resposta fora da lista.
    """
    print("KV cache:\n  1. bf16 - bit-exact (default)\n  2. fp8 - less KV memory, speed not measured")
    resposta = input("KV cache [1]: ").strip() or "1"
    if resposta not in ("1", "2"):
        raise SystemExit(f"'{resposta}' is not in the list: run again and type 1 or 2")
    return "bf16" if resposta == "1" else "fp8"


def serve(argumentos: argparse.Namespace) -> int:
    """Sobe o servidor HTTP com as opções traduzidas.

    @param argumentos Opções de `napkin serve`.
    @return int Código de saída do servidor, ou 0 no `--dry-run`.
    @throws SystemExit Sem o módulo do servidor no pacote, ou pelas conferências de `configuracao_do_modelo`.
    @llmdoc Fica em primeiro plano até Ctrl+C. Com `--model`, a configuração gerada vira o `--engine-config` (também no
            `--dry-run`, que grava os arquivos de `dados/motor` e mostra a linha de comando). Sem `--model`,
            `--engine-config` nem `--simulated`, o modelo vem de `escolher_modelo_servido` e segue como `--model`;
            num terminal interativo e fora do `--dry-run`, o menu pergunta ainda as vagas (sem `--slots` nem
            `--context`) e o KV cache (sem `--kv-cache`). Sem terminal, ficam os padrões. Com o modelo do residente
            (`--model` ou o menu), o servidor roda sob este processo com o catálogo da troca (`napkin.troca`): quando
            o `/chat` pede outro modelo, modo ou perfil, o servidor sai com `CODIGO_SAIDA_TROCA`, a troca é feita aqui
            (`executar_troca`) e o servidor sobe de novo no mesmo console, com o mesmo KV cache.
    """
    if argumentos.modelo_servido is None and argumentos.motor_configuracao is None and not argumentos.motor_simulado:
        argumentos.modelo_servido = escolher_modelo_servido(argumentos.dry_run)
        if sys.stdin.isatty() and not argumentos.dry_run:
            if argumentos.vagas is None and argumentos.contexto is None:
                argumentos.vagas = perguntar_vagas(argumentos.modelo_servido)
            if argumentos.kv_cache is None:
                argumentos.kv_cache = perguntar_kv_cache()
    if argumentos.modelo_servido is None and (argumentos.contexto is not None or argumentos.no_memory_check
                                              or argumentos.kv_cache is not None):
        raise SystemExit("--context, --kv-cache and --no-memory-check need --model")
    if argumentos.modelo_servido is not None:
        argumentos.motor_configuracao, argumentos.vagas = configuracao_do_modelo(
            argumentos.modelo_servido, argumentos.vagas, argumentos.contexto, not argumentos.no_memory_check,
            kv_cache=argumentos.kv_cache or "bf16")
    principal_servidor = PASTA_SERVIDOR.joinpath(*MODULO_SERVIDOR.split("."), "__main__.py")
    ausente = "the HTTP server is not in this package yet"
    if argumentos.modelo_servido is None or argumentos.dry_run:
        return executar_ou_mostrar(argv_servidor(argumentos), principal_servidor, ausente, PASTA_SERVIDOR,
                                   argumentos.dry_run)
    from . import troca as modulo_troca
    ambiente = dict(os.environ, **{modulo_troca.VARIAVEL_CATALOGO: str(modulo_troca.CAMINHO_CATALOGO),
                                   modulo_troca.VARIAVEL_LANCADOR: "1"})
    while True:
        modulo_troca.escrever_catalogo(argumentos.vagas)
        codigo = executar_ou_mostrar(argv_servidor(argumentos), principal_servidor, ausente, PASTA_SERVIDOR, False,
                                     ambiente=ambiente)
        if codigo != modulo_troca.CODIGO_SAIDA_TROCA:
            return codigo
        modulo_troca.executar_troca(argumentos)


def build(argumentos: argparse.Namespace) -> int:
    """Compila o motor de um modelo e instala a saída em `kernels/<id>`.

    @param argumentos Opções (`model`, `--dry-run`).
    @return int 0 com o build instalado, ou com os argv impressos no `--dry-run`.
    @throws SystemExit Modelo desconhecido, ferramenta ausente ou falha de compilação.
    @llmdoc O módulo `build` é importado aqui, só quando o subcomando roda.
    """
    from . import build as modulo_build
    return modulo_build.build(argumentos.model, argumentos.dry_run)


def programs(argumentos: argparse.Namespace) -> int:
    """Gera na CPU os programas estáticos de um contexto do molde e confere com os SHA-256 dele.

    @param argumentos Opções (`model`, `--context`, `--batch`, `--output`).
    @return int 0 com todos os arquivos iguais ao molde.
    @throws SystemExit Modelo desconhecido, contexto fora do molde, destino existente, passo com erro ou SHA-256
            diferente.
    @llmdoc O módulo `programas` é importado aqui, só quando o subcomando roda.
    """
    modelo = modelo_por_id(argumentos.model)
    from . import programas as modulo_programas
    return modulo_programas.programas(modelo["id"], argumentos.contexto, argumentos.batch, Path(argumentos.output))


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
    @llmdoc Sem perfil e com política Bypass só para este processo; não grava nada.
    """
    executavel = shutil.which("powershell") or shutil.which("powershell.exe")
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
    """Confere a edição e o build do Windows.

    @return Resultado Falha fora do Windows e abaixo de `BUILD_WINDOWS_MINIMO` (Windows 10).
    @llmdoc Lê Win32_OperatingSystem.
    """
    if os.name != "nt":
        return Resultado("Windows", "fail", f"running on {sys.platform}", "Run NAPKIN with the Windows Python.")
    so = powershell_json("Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber")
    build = int(so["BuildNumber"])
    if build < BUILD_WINDOWS_MINIMO:
        return Resultado("Windows", "fail", f"{so['Caption']} build {build}", "NAPKIN needs Windows 11.")
    return Resultado("Windows", "ok", f"{so['Caption']} build {build}")


def conferir_gpu() -> Resultado:
    """Confere a GPU Radeon 8060S e a versão do driver de vídeo.

    @return Resultado Falha sem a GPU; aviso com driver mais antigo que o testado.
    @llmdoc Lê Win32_VideoController.
    """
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

    @return Resultado Falha sem a NPU ou sem `xrt-smi`; aviso com driver mais antigo que o testado.
    @llmdoc Lê Win32_PnPSignedDriver pelo nome "NPU Compute Accelerator Device" e procura
            `C:\\Windows\\System32\\AMD\\xrt-smi.exe`.
    """
    drivers = como_lista(powershell_json(
        "Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceName -eq 'NPU Compute Accelerator Device' }"
        " | Select-Object DeviceName, DriverVersion"))
    if not drivers:
        return Resultado("NPU", "fail", "NPU Compute Accelerator Device not found",
                         "Install the AMD NPU driver for Ryzen AI.")
    driver = drivers[0]["DriverVersion"]
    xrt = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "AMD" / "xrt-smi.exe"
    if not xrt.exists():
        return Resultado("NPU", "fail", f"driver {driver}, but {xrt} is missing", "Reinstall the AMD NPU driver (XRT).")
    if versao(driver) < DRIVER_NPU_TESTADO:
        return Resultado("NPU", "warn", f"driver {driver}",
                         "Update the AMD NPU driver (tested: " + ".".join(map(str, DRIVER_NPU_TESTADO)) + ").")
    return Resultado("NPU", "ok", f"driver {driver}, XRT present")


def memoria_gpu_gb() -> float:
    """Lê a memória dedicada da GPU (divisão da memória unificada).

    @return float Gigabytes de `HardwareInformation.qwMemorySize`.
    @throws RuntimeError Se o valor não existir no registro.
    @llmdoc É o valor que o Windows mostra como memória dedicada da GPU.
    """
    bruto = powershell(f"(Get-ItemProperty '{CHAVE_CLASSE_VIDEO}').'HardwareInformation.qwMemorySize'")
    if not bruto:
        raise RuntimeError("GPU dedicated memory not found in the registry")
    return int(bruto) / 2**30


def memoria_fisica_gb() -> float:
    """Lê a RAM física instalada.

    @return float Gigabytes somados dos módulos de Win32_PhysicalMemory.
    @throws RuntimeError Se o PowerShell falhar.
    @llmdoc Inclui a parte reservada para a GPU: é o total da memória unificada.
    """
    return sum(int(m["Capacity"]) for m in como_lista(powershell_json(
        "Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity"))) / 2**30


def exigencia_memoria(modelo: dict) -> dict | None:
    """Exigência de memória medida de um modelo do catálogo.

    @param modelo Entrada do catálogo.
    @return dict | None `{"gpu": GB de memória dedicada da GPU, "fisica": GB de RAM física}`, ou None quando a
            exigência ainda não foi medida (`memory.measured` falso).
    @throws ValueError Se o modelo não tiver o bloco `memory`, ou se estiver marcado como medido sem os dois valores.
    @llmdoc Modelo sem medição nunca é tratado como "cabe": quem chama decide recusar ou avisar.
    """
    memoria = modelo.get("memory")
    if not isinstance(memoria, dict):
        raise ValueError(f"{modelo.get('id')}: catalog entry has no 'memory' block")
    if not memoria.get("measured"):
        return None
    gpu, fisica = memoria.get("gpu_dedicated_gb"), memoria.get("physical_ram_gb")
    if not isinstance(gpu, (int, float)) or not isinstance(fisica, (int, float)):
        raise ValueError(f"{modelo['id']}: 'memory' is marked measured but lacks gpu_dedicated_gb/physical_ram_gb")
    return {"gpu": gpu, "fisica": fisica}


def memoria_cabe(exigencia: dict, gpu: float, fisica: float) -> bool:
    """Diz se a máquina atende a exigência de memória de um modelo.

    @param exigencia Retorno de `exigencia_memoria` (não None).
    @param gpu Memória dedicada da GPU, em GB.
    @param fisica RAM física, em GB.
    @return bool Verdadeiro quando a divisão da GPU e a RAM física são pelo menos as exigidas.
    @llmdoc Arredonda as leituras para o GB inteiro: o Windows informa 64 GB como 63,9 em algumas máquinas.
    """
    return round(gpu) >= exigencia["gpu"] and round(fisica) >= exigencia["fisica"]


def conferir_memoria(modelo_pedido: str | None) -> Resultado:
    """Confere a divisão da GPU e a RAM física contra a exigência dos modelos do catálogo.

    @param modelo_pedido Id do modelo escolhido em `--model`, ou None para conferir contra todos.
    @return Resultado Com modelo pedido: ok se cabe, aviso se a exigência dele ainda não foi medida, falha se não
            cabe. Sem modelo pedido: ok listando os modelos medidos que cabem, falha se nenhum cabe.
    @throws SystemExit Se o modelo pedido não existir no catálogo.
    @llmdoc A correção sugerida é a divisão da GPU que o modelo pede (Variable Graphics Memory / UMA frame buffer).
    """
    gpu, fisica = memoria_gpu_gb(), memoria_fisica_gb()
    leitura = f"GPU {gpu:.0f} GB of {fisica:.0f} GB"
    modelos = carregar_catalogo()
    if modelo_pedido is not None:
        modelo = modelo_por_id(modelo_pedido)
        exigencia = exigencia_memoria(modelo)
        if exigencia is None:
            return Resultado("Memory", "warn", f"{leitura}; {modelo['name']} requirement not measured yet",
                             modelo["memory"].get("pending", ""))
        if not memoria_cabe(exigencia, gpu, fisica):
            return Resultado("Memory", "fail", f"{leitura}; {modelo['name']} needs GPU {exigencia['gpu']} GB of "
                             f"{exigencia['fisica']} GB",
                             f"Assign at least {exigencia['gpu']} GB to the GPU (Variable Graphics Memory / UMA frame "
                             f"buffer) and reboot; {modelo['name']} needs {exigencia['fisica']} GB of RAM.")
        return Resultado("Memory", "ok", f"{leitura}; {modelo['name']} fits")
    cabem = [m["name"] for m in modelos
             if (e := exigencia_memoria(m)) is not None and memoria_cabe(e, gpu, fisica)]
    if not cabem:
        menor = min((e for m in modelos if (e := exigencia_memoria(m)) is not None), key=lambda e: e["gpu"])
        return Resultado("Memory", "fail", f"{leitura}; no measured model fits",
                         f"The smallest measured model needs GPU {menor['gpu']} GB of {menor['fisica']} GB.")
    return Resultado("Memory", "ok", f"{leitura}; fits: {', '.join(cabem)}")


def conferir_energia() -> Resultado:
    """Confere o plano de energia e, com G-Helper, o limite de potência e o boost da CPU.

    @return Resultado Aviso fora do plano "High performance", com limite diferente de `LIMITE_POTENCIA_W` ou com
            boost ligado.
    @llmdoc Sem G-Helper (outras máquinas usam outra ferramenta), só o plano é conferido e o limite fica informado
            como não verificado.
    """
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
    """Confere o tamanho do arquivo de paginação.

    @return Resultado Aviso abaixo de `PAGINACAO_MINIMA_GB`.
    @llmdoc Soma os arquivos de Win32_PageFileUsage (AllocatedBaseSize em MB).
    """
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
    alvo = pasta if pasta.exists() else pasta.anchor or pasta.parent
    livre = shutil.disk_usage(alvo).free / 2**30
    producao = next((m for m in carregar_catalogo() if m["status"] == "production"), None)
    if producao and pesos_prontos(pasta / producao["id"], producao):
        return Resultado("Disk", "ok", f"{livre:.0f} GB free on {Path(alvo).anchor} ({producao['name']} already "
                         "downloaded)")
    if producao and livre < producao["disk_gb"]:
        return Resultado("Disk", "warn", f"{livre:.0f} GB free on {Path(alvo).anchor}",
                         f"{producao['name']} needs about {producao['disk_gb']} GB of disk.")
    return Resultado("Disk", "ok", f"{livre:.0f} GB free on {Path(alvo).anchor}")


def conferir_python_rocm() -> Resultado:
    """Confere o Python 3.12, a instalação do NAPKIN e as wheels do ROCm SDK.

    @return Resultado Falha fora do 3.12 ou, dentro do `.venv` do repositório, sem o ROCm SDK; aviso antes da
            instalação (fora do `.venv`) e com versão do ROCm diferente da testada.
    @llmdoc Fora do `.venv` de `RAIZ` (o `napkin doctor` logo após o clone, pelo Python do sistema), o ROCm ainda não
            foi instalado de propósito: o resultado é aviso com o comando do instalador, não falha. Dentro dele, lê a
            versão de `rocm-sdk-core` pelos metadados do pacote.
    """
    from importlib import metadata
    if sys.version_info[:2] != (3, 12):
        return Resultado("Python/ROCm", "fail", f"Python {sys.version.split()[0]}", "Run NAPKIN with Python 3.12.")
    ambiente = RAIZ / ".venv"
    if not ambiente.is_dir() or Path(sys.prefix).resolve() != ambiente.resolve():
        return Resultado("Python/ROCm", "warn", f"Python {sys.version.split()[0]}, NAPKIN not installed yet",
                         rf"Install it from PowerShell with: {RAIZ}\installer\install.ps1")
    try:
        rocm = metadata.version("rocm-sdk-core")
    except metadata.PackageNotFoundError:
        return Resultado("Python/ROCm", "fail", "ROCm SDK not installed", "Run installer/install.ps1.")
    if rocm != VERSAO_ROCM:
        return Resultado("Python/ROCm", "warn", f"ROCm SDK {rocm}", f"Tested with ROCm SDK {VERSAO_ROCM}.")
    return Resultado("Python/ROCm", "ok", f"Python {sys.version.split()[0]}, ROCm SDK {rocm}")


def conferir_ferramentas_build() -> Resultado:
    """Confere as ferramentas do `napkin build` (MSVC, Windows SDK e SDK do XRT).

    @return Resultado Aviso com o que falta e como instalar; ok com as pastas achadas.
    @llmdoc Só quem compila o motor precisa delas, por isso nunca é falha. Não toca no ROCm SDK (o `rocm-sdk` expandiria
            ~2 GB na primeira chamada).
    """
    from . import build as modulo_build
    faltas = modulo_build.faltas_ferramentas()
    if faltas:
        return Resultado("Build tools", "warn", "missing (only needed for 'napkin build')", "; ".join(faltas))
    return Resultado("Build tools", "ok", f"MSVC {modulo_build.localizar_msvc()}, Windows SDK "
                     f"{modulo_build.localizar_windows_sdk()}, XRT {modulo_build.localizar_xrt()}")


def doctor(argumentos: argparse.Namespace) -> int:
    """Roda todas as conferências e imprime o resultado.

    @param argumentos Opções da linha de comando (`--weights-root` e `--model`).
    @return int 0 sem falha; 1 com alguma falha.
    @llmdoc Uma conferência que não consegue ler o sistema vira falha com a mensagem do erro, sem parar as demais.
            Sem `--model`, a memória é conferida contra todos os modelos medidos do catálogo.
    """
    conferencias = [conferir_windows, conferir_gpu, conferir_npu, lambda: conferir_memoria(argumentos.model),
                    conferir_energia, conferir_paginacao, lambda: conferir_disco(argumentos.weights_root),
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
            recomendação impressa.
    @throws SystemExit Modelo desconhecido, nenhum modelo medido que caiba, modelo pedido que não cabe, disco
            insuficiente para os escolhidos, escolha inválida no menu, e os erros de `baixar_modelo`.
    @llmdoc Cruza a exigência de memória medida de cada modelo (divisão da GPU e RAM física) e o disco da pasta de
            pesos com a máquina. O recomendado é o maior modelo medido que cabe (maior exigência de GPU, depois de RAM);
            modelo sem medição aparece como "not measured" e nunca é recomendado sozinho. Sem `model`, mostra o menu de
            `escolher_modelos` (com `--yes`, baixa o recomendado sem perguntar); com um id, baixa esse modelo pedindo
            [y/N] (aviso quando sem medição); com `all`, baixa os que cabem e os sem medição. O disco livre é conferido
            uma vez contra a soma dos escolhidos cuja pasta ainda não existe (pasta existente = retomada). Modelo já
            baixado e completo (`pesos_prontos`) conta como "downloaded": cabe sem exigir disco e não é baixado de novo.
            Imprime o `api_id` de cada um, o id do modelo nas respostas do servidor HTTP.
    """
    modelos = carregar_catalogo()
    gpu, fisica = memoria_gpu_gb(), memoria_fisica_gb()
    raiz = argumentos.weights_root
    raiz.mkdir(parents=True, exist_ok=True)
    livre = shutil.disk_usage(raiz).free / 2**30
    print(f"GPU memory: {gpu:.0f} GB, RAM: {fisica:.0f} GB, free disk: {livre:.0f} GB\n")
    cabem = []
    texto_baixados = {m["id"] for m in modelos if pesos_prontos(raiz / m["id"], m)}
    visao_pendentes = {m["id"] for m in modelos
                       if m["id"] in texto_baixados and _visao_pendente_no_pull(raiz / m["id"], m)}
    baixados = texto_baixados - visao_pendentes
    for m in modelos:
        exigencia = exigencia_memoria(m)
        baixado = m["id"] in baixados
        so_visao = m["id"] in visao_pendentes
        disco_preciso = 0 if baixado else (DISCO_VISAO_GB if so_visao else m["disk_gb"])
        if exigencia is None:
            sufixo = ", downloaded" if baixado else (", vision missing" if so_visao else "")
            situacao = "not measured" + sufixo
        elif memoria_cabe(exigencia, gpu, fisica) and livre >= disco_preciso:
            situacao = "downloaded" if baixado else ("fits (vision missing)" if so_visao else "fits")
            cabem.append((exigencia["gpu"], exigencia["fisica"], m))
        else:
            situacao = "does not fit"
        print(f"  {m['id']:<20} {m['name']:<38} {m['status']:<13} {m['disk_gb']:>4} GB  {situacao}")
    sem_medicao = [m for m in modelos if exigencia_memoria(m) is None]
    recomendado = max(cabem, key=lambda c: (c[0], c[1]))[2] if cabem else None
    perguntar = not argumentos.yes
    if argumentos.model == TODOS_MODELOS:
        if recomendado is None:
            raise SystemExit("no measured model fits this machine; run 'napkin doctor'")
        escolhidos = [m for *_, m in sorted(cabem, key=lambda c: (c[0], c[1]), reverse=True)] + sem_medicao
    elif argumentos.model:
        escolhido = modelo_por_id(argumentos.model)
        if exigencia_memoria(escolhido) is None:
            print(f"\nWarning: {escolhido['memory'].get('pending', 'memory requirement not measured yet')}")
        elif all(m is not escolhido for *_, m in cabem):
            raise SystemExit(f"{escolhido['id']} does not fit this machine; run 'napkin doctor --model {escolhido['id']}'")
        escolhidos = [escolhido]
    else:
        if recomendado is None:
            raise SystemExit("no measured model fits this machine; run 'napkin doctor'")
        print(f"\nRecommended: {recomendado['id']}")
        print(f"API model id when served: {recomendado['api_id']}")
        if argumentos.recommend_only:
            return 0
        if argumentos.yes:
            escolhidos = [recomendado]
        else:
            escolhidos = escolher_modelos(recomendado, cabem, sem_medicao, baixados, visao_pendentes)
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
    for escolhido in escolhidos:
        baixar_modelo(escolhido, raiz, perguntar)
    from . import release
    for m in todos_escolhidos:
        if pesos_prontos(raiz / m["id"], m):
            print()
            release.garantir_pacote(m["id"], PASTA_KERNELS_PADRAO / m["id"], raiz / m["id"],
                                    PASTA_DADOS_DOWNLOADS / m["id"])
    return 0


def avisar_hf_token() -> None:
    """Avisa quando o download vai sem token do Hugging Face e diz como configurar.

    @return None
    @llmdoc O Hugging Face limita a vazão de downloads anônimos. O `huggingface_hub` e o conversor do Qwen4 leem
            `HF_TOKEN` (ou `HUGGING_FACE_HUB_TOKEN`) do ambiente; sem nenhuma das duas, imprime o passo a passo no
            PowerShell. Não é erro: o download segue anônimo.
    """
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    print("\nTip: no Hugging Face token found, so downloads are rate-limited. For faster downloads, create a free "
          "read token at https://huggingface.co/settings/tokens and set it before 'napkin pull':\n"
          '  $env:HF_TOKEN = "hf_..."          # this PowerShell window only\n'
          '  setx HF_TOKEN "hf_..."            # permanent (open a new terminal afterwards)', flush=True)


def escolher_modelos(recomendado: dict, cabem: list, sem_medicao: list[dict], baixados: set[str],
                     visao_pendentes: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """Pergunta à pessoa quais modelos baixar.

    @param recomendado Modelo recomendado (o maior medido que cabe).
    @param cabem Tuplas (GB de GPU, GB de RAM, modelo) dos modelos medidos que cabem.
    @param sem_medicao Modelos ainda sem exigência de memória medida.
    @param baixados Ids dos modelos já baixados e completos.
    @param visao_pendentes Ids cujo texto já está completo e falta apenas a torre de visão (~1 GB).
    @return list[dict] Modelos escolhidos, na ordem do menu; lista vazia quando a pessoa cancela.
    @throws SystemExit Se a resposta não for uma das opções do menu.
    @llmdoc Enter escolhe o recomendado; um número escolhe aquele modelo; `a` escolhe todos os do menu; `q` cancela.
            O menu traz o recomendado primeiro, depois os demais que cabem e por fim os sem medição; modelo já baixado
            aparece marcado e não soma no total de `a`.
    """
    opcoes = [recomendado] + [m for *_, m in sorted(cabem, key=lambda c: (c[0], c[1]), reverse=True)
                              if m is not recomendado] + sem_medicao
    print("\nWhich model do you want to download?")
    for numero, m in enumerate(opcoes, start=1):
        notas = [n for n, sim in (("recommended", m is recomendado), ("memory not measured yet", m in sem_medicao),
                                  ("already downloaded", m["id"] in baixados),
                                  ("vision tower missing", m["id"] in visao_pendentes)) if sim]
        gb_item = TAMANHO_VISAO_GB if m["id"] in visao_pendentes else m["disk_gb"]
        print(f"  {numero}) {m['id']}  {gb_item} GB{' (' + ', '.join(notas) + ')' if notas else ''}")
    total_gb = sum(TAMANHO_VISAO_GB if m["id"] in visao_pendentes else m["disk_gb"]
                   for m in opcoes if m["id"] not in baixados)
    print(f"  a) all of the above  {total_gb} GB to download")
    print("  q) cancel")
    resposta = input("Choice [1]: ").strip().lower()
    if resposta == "q":
        return []
    if resposta == "a":
        return opcoes
    if resposta == "":
        return [recomendado]
    if resposta.isdigit() and 1 <= int(resposta) <= len(opcoes):
        return [opcoes[int(resposta) - 1]]
    raise SystemExit(f"invalid choice {resposta!r}: answer a number from 1 to {len(opcoes)}, 'a' or 'q'")


def baixar_modelo(escolhido: dict, raiz: Path, perguntar: bool) -> None:
    """Baixa (e converte, quando o catálogo pede) um modelo para `<raiz>/<id>` e confere a pasta.

    @param escolhido Entrada do catálogo.
    @param raiz Raiz dos pesos.
    @param perguntar Verdadeiro para pedir confirmação [y/N] antes de baixar.
    @return None
    @throws SystemExit Modelo com bloqueio `conversion`, conversor desconhecido, falha de conversão/download ou pasta
            baixada que não passa em `conferir_pesos` (ou torre de visão inválida quando exigida pelo molde).
    @llmdoc Modelos já no formato do motor usam `huggingface_hub.snapshot_download`; modelos com bloco `converter`
            usam `conversor_qwen4.py` (só NumPy), com retomada por shard e extração streaming da torre de visão em
            `<raiz>/<id>/vision` quando `models/engines/<id>.json` declara `visao` (se o texto já estiver pronto e
            faltar só a torre de visão, baixa apenas os ~852 MiB via `extrair_torre_visao_qwen4`). O espaço em disco já
            foi conferido pelo `pull` para todos os escolhidos.
    """
    from . import pacote

    print(f"\n{escolhido['name']}  (API model id when served: {escolhido['api_id']})")
    if escolhido.get("conversion"):
        raise SystemExit(f"{escolhido['id']} cannot be downloaded ready to run yet: {escolhido['conversion']}")
    conversor = escolhido.get("converter")
    destino = raiz / escolhido["id"]
    extrair_visao = _modelo_exige_visao_no_pull(escolhido)
    destino_visao = destino / pacote.SUBPASTA_VISAO_PESOS
    shard_visao = destino_visao / pacote.NOME_SHARD_VISAO
    so_visao = (
        conversor is not None
        and extrair_visao
        and pesos_prontos(destino, escolhido)
        and not pacote.validar_shard_visao(shard_visao)[0]
    )
    if conversor is not None:
        tipo_conv = conversor.get("type") if isinstance(conversor, dict) else None
        if tipo_conv != "qwen4_mxfp4_plefp8":
            raise SystemExit(f"{escolhido['id']}: unsupported converter type {tipo_conv!r} in {CATALOGO}")
        resumo_conv = conversor.get("summary") or "Streaming conversion to engine format (NumPy only, no PyTorch)."
        if so_visao:
            print("Vision tower: streaming 333 BF16 visual tensors (~852 MiB) without re-downloading text weights.")
        else:
            print(f"Conversion: {resumo_conv}")
    if so_visao:
        prompt_confirmacao = f"Download vision tower for {escolhido['huggingface']} (~0.9 GB)? [y/N] "
    elif conversor is not None:
        prompt_confirmacao = f"Download and convert {escolhido['huggingface']}? [y/N] "
    else:
        prompt_confirmacao = f"Download {escolhido['huggingface']}? [y/N] "
    if perguntar and input(prompt_confirmacao).strip().lower() != "y":
        return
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
            operacao = "vision tower extraction" if so_visao else "conversion"
            raise SystemExit(f"{operacao} failed for {escolhido['id']}: {mensagem}") from None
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
    proximo = (f"napkin resident --model {escolhido['id']}" if raiz.resolve() == PASTA_PESOS_PADRAO.resolve()
               else f"napkin resident --weights {destino}")
    print(f"Weights ready in {destino}\nStart the engine with: {proximo}")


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
    medico.add_argument("--weights-root", type=Path, default=PASTA_PESOS_PADRAO,
                        help="folder that holds the downloaded models, for the disk check (default: %(default)s)")
    medico.add_argument("--model", help="check the memory against this model id only")
    medico.set_defaults(funcao=doctor)
    puxar = sub.add_parser("pull", allow_abbrev=False, help="choose and download a model")
    puxar.add_argument("model", nargs="?", help=f"model id from models/catalog.json, or '{TODOS_MODELOS}' for every "
                       "model that fits (without it, a menu lets you choose)")
    puxar.add_argument("--weights-root", type=Path, default=PASTA_PESOS_PADRAO,
                       help="download into <folder>\\<model id> (default: %(default)s)")
    puxar.add_argument("--yes", action="store_true", help="download without asking")
    puxar.add_argument("--recommend-only", action="store_true", help="print the recommendation and stop")
    puxar.set_defaults(funcao=pull)
    compilar = sub.add_parser("build", allow_abbrev=False,
                              help=f"compile the engine of a model into {PASTA_KERNELS_PADRAO}\\<model id> (developers)")
    compilar.add_argument("model", help="model id from models/catalog.json")
    compilar.add_argument("--dry-run", action="store_true", help="find the tools and print the compiler commands")
    compilar.set_defaults(funcao=build)
    gerar = sub.add_parser("programs", allow_abbrev=False,
                           help="generate on the CPU the engine programs of a context and check them against the "
                           "SHA-256 in models\\engines\\<id>.json (developers)")
    gerar.add_argument("model", help="model id from models/catalog.json")
    gerar.add_argument("--context", dest="contexto", type=inteiro_positivo, required=True, metavar="N",
                       help="tokens per slot (one of the contexts in models\\engines\\<id>.json)")
    gerar.add_argument("--batch", action="store_true",
                       help="also generate programs\\batch-<N> (2, 3 and 4 slots), reusing programs\\b1-<N> if it "
                       "is already in --output")
    gerar.add_argument("--output", required=True, metavar="DIR",
                       help="folder that receives programs\\b1-<N> and programs\\batch-<N> (the napkin package "
                       "--source layout)")
    gerar.set_defaults(funcao=programs)
    residente = sub.add_parser("resident", allow_abbrev=False,
                               help="load the weights on the GPU and keep them there (napkin-resident.exe)")
    residente.add_argument("--model", dest="model", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="ID", help="model id (default: the only model downloaded into "
                           f"{PASTA_PESOS_PADRAO}, a menu when there are several, or the model of --weights)")
    residente.add_argument("--weights", dest="weights", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="DIR", help=f"weights folder (default: {PASTA_PESOS_PADRAO}\\<model id>); passed "
                           "verbatim, so the engine config must use the same text")
    residente.add_argument("--kernels", dest="kernels", action=OpcaoUnica, type=texto_nao_vazio, default=None,
                           metavar="DIR", help=f"engine build folder with {NOME_EXECUTAVEL_RESIDENTE} and "
                           f"{NOME_CODIGO_GPU} (default: {PASTA_KERNELS_PADRAO}\\<model id>)")
    registrar_traducoes(residente, TRADUCOES_RESIDENTE)
    residente.add_argument("--fast", dest="fast", action=OpcaoUnica, nargs=0, const=True, default=False,
                           help="opt-in fast mode: requantize validated GDN/QSA/MTP dense projections to MXFP4 W4A16 "
                           "at load time (uses fast_mode from models/catalog.json; same weights on disk)")
    residente.add_argument("--no-keep-alive", dest="no_keep_alive", action=OpcaoUnica, nargs=0, const=True,
                           default=False, help="diagnostics only: unload the weights after each control session "
                           "(the HTTP server cannot attach to such a resident)")
    residente.add_argument("--no-delta-e8m0", dest="no_delta_e8m0", action=OpcaoUnica, nargs=0, const=True,
                           default=False, help="keep the raw MoE E8M0 scale banks instead of the lossless Delta-E8M0 "
                           "compression (uses ~2.9 GiB more GPU memory)")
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
                        help="folder with the package layout (programs, npu, draft-selection, dflash2)")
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
                        metavar="N", help="with --model: tokens per slot (default: the largest the engine programs "
                        "offer for --slots that fits this machine's free GPU memory and RAM)")
    servir.add_argument("--kv-cache", dest="kv_cache", action=OpcaoUnica, choices=("bf16", "fp8"), default=None,
                        help="with --model: QSA KV cache format: bf16 (default, bit-exact) or fp8 (opt-in OCP FP8 "
                        "E4M3FN, ~50%% KV memory savings); with no --model, the menu asks")
    servir.add_argument("--no-memory-check", dest="no_memory_check", action="store_true",
                        help="with --model, package authors: serve a slots x context the template has not measured "
                        "yet (the engine fails at start if it does not fit)")
    servir.add_argument("--dry-run", action="store_true", help="print the server command line and stop")
    servir.set_defaults(funcao=serve)
    return parser


def principal() -> int:
    """Executa o subcomando pedido.

    @return int Código de saída.
    @llmdoc Ponto de entrada de `python napkin.py`.
    """
    argumentos = montar_argumentos().parse_args()
    return argumentos.funcao(argumentos)


if __name__ == "__main__":
    sys.exit(principal())
